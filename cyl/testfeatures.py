"""One example per feature from the reference images, rendered + meshed (watertight / one-piece check)."""
import sys, time, numpy as np, vasegen, render
CASES = [
    ("organic lattice tulip", dict(fam="tulip", surf="smooth", open="organic", rim=True)),
    ("dense diamond lattice gourd", dict(fam="gourd", surf="smooth", open="lattice")),
    ("lattice + swept fins", dict(fam="teardrop", surf="fins", open="lattice")),
    ("square grid", dict(fam="ovoid", surf="smooth", open="grid")),
    ("bubbles bell", dict(fam="bell", surf="smooth", open="bubbles")),
    ("perforated cone", dict(fam="tapered", surf="smooth", open="perforated")),
    ("orb with holes", dict(fam="orb", surf="smooth", open="bubbles")),
    ("voronoi", dict(fam="ovoid", surf="smooth", open="voronoi")),
    ("spiral slots", dict(fam="teardrop", surf="smooth", open="slots")),
    ("calla folds", dict(fam="calla", surf="folds")),
    ("star", dict(fam="cylinder", surf="star")),
    ("low-poly", dict(fam="ovoid", surf="lowpoly")),
    ("low-poly pot", dict(fam="squat", surf="lowpoly")),
    ("stacked cones", dict(fam="stacked", surf="smooth")),
    ("lean + slant rim", dict(fam="teardrop", surf="smooth", lean=True, rim=True)),
    ("cup blue interior", dict(fam="cylinder", surf="smooth", mat="matte", inside=True)),
    ("orb short neck", dict(fam="orb", surf="smooth", open=None)),
    ("carved pebble", dict(fam="pebble", surf="carved")),
]
seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
xs, caps, rows = [], [], []
for k, (name, f) in enumerate(CASES):
    x, c, m = vasegen.sample(seed0 * 1000 + k, force=f)
    t = time.time(); me = vasegen.to_mesh(x)
    rows.append((name, me.is_watertight and me.volume > 0, len(me.split(only_watertight=False)), len(me.faces), time.time() - t))
    xs.append(x); caps.append(f"[{name}] {c}")
render.sheet(xs, caps, path=f"out/features_{seed0}.png")
for r in rows: print(f"{r[0]:28s} watertight={r[1]} bodies={r[2]} faces={r[3]} {r[4]:.1f}s")
