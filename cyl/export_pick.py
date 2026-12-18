"""Export a gallery pick to a printable STL (mm) and a coloured GLB.
  python export_pick.py ../results/gallery50 17 --height_mm 200"""
import argparse, json, os, numpy as np
import vasegen, postproc, cutouts, clean
ap = argparse.ArgumentParser(); ap.add_argument("gallery"); ap.add_argument("n", type=int)
ap.add_argument("--height_mm", type=float, default=200.0)
ap.add_argument("--no_sym", dest="sym", action="store_false")
a = ap.parse_args()
prompt = json.load(open(f"{a.gallery}/prompts.json"))[f"{a.n:02d}"]
x = np.load(f"{a.gallery}/maps/{a.n:02d}.npy").astype(np.float32)
if a.sym: x = postproc.symmetrize(x)
hires = None
x, hires = clean.clean(x, prompt, seed=a.n)   # same as gallery.py
os.makedirs(f"{a.gallery}/export", exist_ok=True); base = f"{a.gallery}/export/{a.n:02d}"
vasegen.to_mesh(x, hires=hires).export(base + ".glb")
p = vasegen.to_mesh(x, height_mm=a.height_mm, hires=hires); p.visual = p.visual.__class__(); p.export(base + ".stl")
print(base + ".stl", "watertight" if p.is_watertight else "NOT watertight", "|", prompt)
