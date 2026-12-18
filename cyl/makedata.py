"""python makedata.py N out [focus]   focus = oversample cut-outs, cages and calla/lily wraps (r4 fine-tune set)."""
import numpy as np, json, sys
from multiprocessing import Pool
import vasegen

FOCUS = False
# focus mix: openwork (motif shapes most), outer cages, calla wraps, lily petal wraps, folded calla vases
FOCUS_CATS = [("open_motif", 0.22), ("open_other", 0.10), ("cage", 0.16), ("calla_wrap", 0.10), ("petals", 0.05),
              ("calla", 0.05), ("slab", 0.10), ("origami", 0.09), ("layered", 0.07), ("relief", 0.06),
              ("texture", 0.08), ("overlay", 0.10)]
OTHER_OPEN = ["lattice", "slots", "slats", "voronoi", "perforated", "organic", "grid", "bubbles"]


def focus_force(s):
    rng = np.random.default_rng(s + 7_000_000)
    names = [c for c, _ in FOCUS_CATS]; p = np.array([w for _, w in FOCUS_CATS]); p /= p.sum()
    cat = names[rng.choice(len(names), p=p)]
    modern = [k for k in vasegen.SHAPES if k not in vasegen.HIST_PROFILES and k not in ("pebble", "calla")]
    if cat == "open_motif":
        return {"open": "motif", "fam": vasegen.pick(rng, modern), "shell": None, "handles": None}
    if cat == "open_other":
        return {"open": vasegen.pick(rng, OTHER_OPEN), "fam": vasegen.pick(rng, modern), "shell": None, "handles": None}
    if cat == "calla":
        return {"fam": "calla"}
    if cat == "slab":
        return {"fam": "slab"}
    if cat == "origami":
        return {"surf": "origami", "fam": "lantern" if rng.random() < 0.5 else vasegen.pick(rng, ["barrel", "flared", "cylinder", "tapered", "shouldered", "squat", "ovoid"])}
    if cat == "layered":
        return {"surf": "layered", "fam": vasegen.pick(rng, ["teardrop", "ovoid", "pear", "bulbous", "bottle", "slender", "orb"]),
                "mat": vasegen.pick(rng, ["split", "split", "ombre", "matte", "matte", "glazed"]), "shell": None, "handles": None}
    if cat == "texture":     # swept lines / embossed shapes as the main surface
        return {"surf": vasegen.pick(rng, ["swept_lines", "emboss"]), "fam": vasegen.pick(rng, modern)}
    if cat == "overlay":     # any surface with a second texture added on top
        return {"overlay": True, "fam": vasegen.pick(rng, modern)}
    if cat == "relief":
        return {"surf": vasegen.pick(rng, ["crosshatch", "honeycomb_relief", "melon"]), "fam": vasegen.pick(rng, modern)}
    return {"shell": cat, "handles": None, "fam": vasegen.pick(rng, modern)}


def one(s):
    x, c, m = vasegen.sample(s, focus_force(s) if FOCUS else None)
    return x.astype(np.float16), c, m


if __name__ == "__main__":
    N = int(sys.argv[1]); out = sys.argv[2]; FOCUS = len(sys.argv) > 3 and sys.argv[3] == "focus"
    base = 3_000_000 if FOCUS else 1_000_000
    X = np.lib.format.open_memmap(out + "_maps.npy", mode="w+", dtype=np.float16, shape=(N, vasegen.sample(0)[0].shape[0], vasegen.Z, vasegen.T))
    caps, metas = [], []
    with Pool(16) as p:
        for i, (x, c, m) in enumerate(p.imap(one, range(base, base + N), chunksize=64)):
            X[i] = x; caps.append(c); metas.append({k: (float(v) if isinstance(v, float) else v) for k, v in m.items()})
            if i % 2500 == 0: print(i, flush=True)
    X.flush()
    json.dump({"captions": caps, "meta": metas}, open(out + "_caps.json", "w"))
    print("done", N)
