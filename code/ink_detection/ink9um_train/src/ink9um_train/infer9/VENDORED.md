# infer9: the sentinel's inference engine

`variants9.py` and `bank9.py` are ink_detection_iteration's consensus package scripts (`consensus/src/ink_consensus/`),
which `select_model.run_variants` and `sentinel.py` run. That package was removed from ink_detection_iteration on
2026-10-08; these copies come from the git mirror `local_pipeline` at commit a29cd76 (2026-10-08), unchanged except:

- `variants9.main` first calls `ink9um_train.r3d.install()`: with `INK9UM_ARCH=r3d50` the official `configure_model`
  rebuilds a checkpoint as the PHerc. 1667 network (r3d.py); without it nothing changes.

They run in ink9um_train's environment (`.venv`): the official inference pieces (`vesuvius.ink_detection.inference`)
build each model from its checkpoint, normalise each patch and blend the tiles, as the official command does.
