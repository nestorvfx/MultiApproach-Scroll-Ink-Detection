"""Paris 4 w02 fine render under the phase-transfer filters: does one reproduce the Diamond scan of the same papyrus
(openness, face offset, ink profile; then the stored models' AUC)? Writes renders + an inference job."""
import sys, os, json
sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
import numpy as np, torch, zarr, covariates as C
from pathlib import Path
from PIL import Image
from verify_items import write_render
Image.MAX_IMAGE_PIXELS = None
dev = "cuda"
d = "/workspace/an/ft/data/w02fine"
v = np.asarray(zarr.open_array(d + "/base.zarr", mode="r")[:])
valid = (v > 0).all(0)
ink = np.asarray(Image.open(d + "/ink.png")) > 0
sup = np.asarray(Image.open(d + "/supervision.png")) > 0
L, H, W = v.shape
K = 10
x = torch.from_numpy(v).to(dev).float()
out = Path("/workspace/geom/dls/w02fine__pag")
renders = []
settings = [(a, b) for a, b in ((0, 2), (0, 4), (0, 8), (0, 16), (2, 0), (4, 0), (4, 2))]
for a_, b_ in settings:
    name = f"a{a_}b{b_}"
    pad = 16
    xp = torch.cat([x[:pad].flip(0), x, x[-pad:].flip(0)], 0)
    Fq = torch.fft.rfftn(xp)
    fz = torch.fft.fftfreq(xp.shape[0], device=dev).view(-1, 1, 1)
    fy = torch.fft.fftfreq(H, device=dev).view(1, -1, 1)
    fx = torch.fft.rfftfreq(W, device=dev).view(1, 1, -1)
    k2 = (2 * np.pi) ** 2 * (fz ** 2 + fy ** 2 + fx ** 2)
    t = torch.fft.irfftn(Fq * ((1 + a_ * k2) / (1 + b_ * k2)).clamp(max=4.0), s=xp.shape)[pad:pad + L]
    t = torch.where(x > 0, t.clamp(1, 255), x).round().byte().cpu().numpy()
    del Fq, k2, xp
    torch.cuda.empty_cache()
    write_render(out / name, t, valid)
    renders.append({"id": f"w02fine__pag/{name}", "dir": str(out / name), "surface_layer": K, "out": str(out / name / "maps")})
    c = C.covariates(t, K, valid)
    m = C.half(sup & valid) & c["valid"]
    s = t[:, ::4, ::4][:, valid[::4, ::4]].astype(np.float32)
    lo, hi = np.percentile(s, [2, 98])
    diff = (t[K + 7].astype(np.float32) - t[K + 8])[valid & sup & (t[K + 7] < (lo + hi) / 2)]
    sd = 1.4826 * np.median(np.abs(diff)) / np.sqrt(2)
    prof = [(t[k][sup & valid & ink].mean() - t[k][sup & valid & ~ink].mean()) / sd for k in range(K - 5, K + 7)]
    print(f"{name:7s} openness median {np.median(c['openness'][m]):.2f} | face off (um) median {np.median(c['face_off'][m]) * 9.6:+.1f} | ink/noise K-5..K+6: " + " ".join(f"{p:+.2f}" for p in prof), flush=True)
models = [{"id": "A", "path": "/workspace/fl/2_models/A_ink9um_all1-w256/A_ckpt_035000.pth"},
          {"id": "C", "path": "/workspace/fl/2_models/C_ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth"},
          {"id": "D", "path": "/workspace/fl/2_models/D_ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth", "arch": "r3d50"}]
models = [{**m, "views": ["base"], "directions": ["f"]} for m in models]
Path("/workspace/geom/dls/job_pag.json").write_text(json.dumps({"models": models, "renders": renders, "batch_size": 64}, indent=1))
print("job written")
