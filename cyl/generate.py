"""Prompt -> vase. Writes a coloured GLB, a printable STL (mm) and a preview PNG per sample.

  python generate.py "soft spiral tall slender vase" --n 4 --height_mm 200
"""
import argparse, os, re
import numpy as np, torch
from PIL import Image
import train, render, vasegen, postproc, cutouts, clean


def load(ckpt, device="cuda"):
    unet = train.make_unet().to(device)
    ck = torch.load(ckpt, map_location=device)
    unet.load_state_dict(ck["ema"]); unet.eval()
    return unet, train.Text(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--ckpt", default=os.path.join(os.path.dirname(__file__), "runs/r3/ckpt.pt"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--height_mm", type=float, default=200.0)
    ap.add_argument("--out", default="gen")
    ap.add_argument("--no_sym", dest="sym", action="store_false", help="skip the symmetry/smoothing clean-up")
    a = ap.parse_args()
    unet, text = load(a.ckpt)
    ys = train.sample(unet, text, [a.prompt] * a.n, steps=a.steps, cfg=a.cfg, seed=a.seed)
    slug = re.sub(r"[^a-z0-9]+", "_", a.prompt.lower()).strip("_")[:60]
    os.makedirs(a.out, exist_ok=True)
    for i, y in enumerate(ys):
        base = f"{a.out}/{slug}_s{a.seed}_{i}"
        y = postproc.symmetrize(y) if a.sym else y.copy()   # symmetric holes/relief + smoothing
        hires = None
        y, hires = clean.clean(y, a.prompt, seed=a.seed * 100 + i)   # solid unless the prompt asks for a hole pattern
        if y.shape[0] > 4 and hires is None:   # same one-piece wall the mesh gets, so the preview matches the print
            y[4] = vasegen.repair_mask(y[4])
        ys[i] = y
        m = vasegen.to_mesh(y, hires=hires)
        m.export(base + ".glb")
        p = vasegen.to_mesh(y, height_mm=a.height_mm, hires=hires); p.visual = p.visual.__class__()  # no colours in STL
        p.export(base + ".stl")
        Image.fromarray(render.render(y, res=512)).save(base + ".png")
        print(base, "watertight" if m.is_watertight else "NOT watertight")
    render.sheet(list(ys), [a.prompt] * a.n, cols=min(a.n, 4), path=f"{a.out}/{slug}_s{a.seed}_sheet.png")


if __name__ == "__main__":
    main()
