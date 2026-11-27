"""The GPU augmentation one batch ahead (INK9UM_AUG_OVERLAP=1).

Inline, the augmentation (augment.GpuAugment and geom_aug) runs before each forward pass, and its many small launches
and host waits leave the GPU idle for ~0.1 s per batch on a B200. Here a background thread takes the training loader's
next batch, with its host-to-device copies and the augmentation on a side CUDA stream, while the model trains on the
current one. The main stream waits on the batch's event and the batch's tensors are recorded on it, so the caching
allocator never reuses them early.

The training sees exactly what it sees inline: the same batches in the same order (one producer). The augmentation's
own random generators (a numpy generator and its CUDA generator) are drawn in the same order. It runs outside autocast
and gradients, as inline: both are thread-local. The batch arrives without `image_u8`, so the trainer's
prepare_model_input does not augment it again.

If the producer fails, the error is logged and the iterator falls back to the inline path for the rest of the run, so
a fault here cannot crash-loop a paid run (the batch in flight is lost, which is logged).
"""
from __future__ import annotations

import os
import queue
import threading

ENV = "INK9UM_AUG_OVERLAP"
_END = object()


class _AheadIterator:
    def __init__(self, loader_iter, aug):
        import torch

        self._it, self._aug = loader_iter, aug
        self._stream = torch.cuda.Stream(device=aug.device)
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._inline = False
        self._thread = threading.Thread(target=self._produce, name="aug-ahead", daemon=True)
        self._thread.start()

    def _produce(self) -> None:
        import torch

        try:
            while True:
                with torch.cuda.stream(self._stream):
                    try:
                        batch = next(self._it)          # the loader's own device copy runs on this stream
                    except StopIteration:
                        self._q.put((_END, None))
                        return
                    if isinstance(batch, dict) and "image_u8" in batch:
                        self._aug(batch)
                    ready = torch.cuda.Event()
                    ready.record(self._stream)
                self._q.put((batch, ready))
        except BaseException as e:                       # noqa: BLE001 - handed to the consumer
            self._q.put((e, None))

    def __iter__(self):
        return self

    def __next__(self):
        import torch

        if self._inline:                                 # after a producer fault: the official inline path
            return next(self._it)
        batch, ready = self._q.get()
        if batch is _END:
            raise StopIteration
        if isinstance(batch, BaseException):
            if isinstance(batch, (KeyboardInterrupt, SystemExit)):
                raise batch
            print(f"aug overlap: the producer failed ({type(batch).__name__}: {batch}); one batch lost, the rest of "
                  f"the run augments inline", flush=True)
            self._inline = True
            return next(self._it)
        main = torch.cuda.current_stream()
        main.wait_event(ready)
        _record(batch, main)
        return batch


def _record(obj, stream) -> None:
    """Every CUDA tensor in the batch (nested too) marked as used on the main stream: the caching allocator then keeps
    its memory until the main stream's work on it is done, although the side stream allocated it."""
    import torch

    if torch.is_tensor(obj):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, dict):
        for v in obj.values():
            _record(v, stream)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _record(v, stream)


class _AheadLoader:
    """The prepared training loader, iterated one augmented batch ahead; everything else is the loader's own."""

    def __init__(self, loader, aug):
        self._loader, self._aug = loader, aug

    def __iter__(self):
        return _AheadIterator(iter(self._loader), self._aug)

    def __len__(self):
        return len(self._loader)

    def __getattr__(self, name):
        return getattr(self._loader, name)


def install(aug) -> bool:
    """Wrap the training loader the official trainer prepares (`accelerator.prepare(model, optimizer, train_loader,
    val_loader)`: the third of four) when INK9UM_AUG_OVERLAP=1. Returns whether it is on."""
    if os.environ.get(ENV) != "1" or aug is None:
        return False
    import accelerate

    original = accelerate.Accelerator.prepare
    if getattr(original, "_ink9um_overlap", False):
        return True

    def prepare(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if len(args) == 4 and isinstance(out, (tuple, list)) and len(out) == 4:
            out = (out[0], out[1], _AheadLoader(out[2], aug), out[3])
            print("aug overlap: the training batches are augmented one ahead on a side stream", flush=True)
        return out

    prepare._ink9um_overlap = True
    accelerate.Accelerator.prepare = prepare
    return True
