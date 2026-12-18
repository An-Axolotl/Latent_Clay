"""Meshes with holes, before/after programmed cut-outs: exports PLYs + prints watertight/bodies.
  python cutout_check.py <results_dir with maps/> <out_dir> [seed]"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import prompts, vasegen as V, postproc, cutouts
src, out = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
P = getattr(prompts, os.environ.get("PROMPTS", "ALL3"))
os.makedirs(out + "/ply", exist_ok=True); rows = []
for i, p in enumerate(P):
    spec = cutouts.parse(p)
    if spec is None or not os.path.exists(f"{src}/maps/{i}_s{seed}.npy"):
        continue
    x = postproc.symmetrize(np.load(f"{src}/maps/{i}_s{seed}.npy").astype(np.float32))
    t = time.time()
    m0 = V.to_mesh(x)
    xs, hires, sp = cutouts.program(x, p)
    m1 = V.to_mesh(xs, hires=hires)
    b0, b1 = len(m0.split(only_watertight=False)), len(m1.split(only_watertight=False))
    m0.export(f"{out}/ply/{i:02d}_before.ply"); m1.export(f"{out}/ply/{i:02d}_after.ply")
    rows.append(dict(i=i, prompt=p, spec={k: v for k, v in (sp or {}).items()}, used_hires=hires is not None,
                     before=[bool(m0.is_watertight), b0], after=[bool(m1.is_watertight), b1]))
    print(i, p, "|", sp and {k: sp[k] for k in ("kind", "shape", "target", "n")}, "| before", rows[-1]["before"], "after", rows[-1]["after"],
          f"{time.time()-t:.0f}s", flush=True)
json.dump(rows, open(f"{out}/check.json", "w"), indent=1)
