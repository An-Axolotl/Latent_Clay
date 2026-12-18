"""Programmed cut-outs: when the prompt names a hole pattern, the wall (or outer cage) holes are redrawn from the
exact shape formulas in vasegen, on a grid `res` times finer than the 128 x 128 map, and the mesher reads that
fine mask directly. The model still decides where the holes go (the open band), the rim cut and the shape of the
vase; the program makes the holes clean, symmetric and the shape that was asked for.

    xs, hires, spec = program(x, prompt)          # x: (C,128,128) map after postproc.symmetrize
    mesh = vasegen.to_mesh(xs, hires=hires)
"""
import contextlib, re
import numpy as np
from scipy.ndimage import map_coordinates
import vasegen as V
from postproc import _spec_k

HOLE_WORDS = r"cut-?outs?|cut out|openwork|holes?|pierced|perforat|lattice|cage|slots?|slotted|slats?|windows?|voronoi|" \
             r"\bmesh\b|\bopen\b|fretwork|reticulated|gaps|honeycomb|kaleidoscope|slices?|sliced|slits?"
RELIEF_WORDS = r"textur|relief|dimpl|emboss|raised|quilted"
STRICT_HOLES = r"cut-?outs?|cut out|openwork|holes?|pierced|perforat|cage|voronoi|slots?|see.through|slices?|sliced|slits?"
NOT_HOLES = r"see-through|window|through the middle|hollow cent|donut"          # slab windows: the model draws those
SHAPES = [   # (kind, motif shape / perforated shape, regex), most specific first
    ("motif", "triangle", r"triang"),
    ("motif", "quatrefoil", r"quatrefoil|clover"),
    ("motif", "chevron", r"chevron|herringbone|zigzag (slot|cut)"),
    ("motif", "star", r"\bstars?\b|star-pierced|starry"),
    ("motif", "scale", r"scale|crescent"),
    ("motif", "wave", r"wav(y|e)|curv(ed|ing) (slot|cut)|undulating slot"),
    ("motif", "hex", r"hex|honeycomb"),
    ("motif", "brick", r"brick"),
    ("motif", "arch", r"\barch(ed|es)?\b|arcade"),
    ("motif", "cross", r"(?<!criss-)\bcross(es)? (cut|hole|pattern)|plus-shaped"),
    ("motif", "rect", r"rectang|square window"),
    ("motif", "circle", r"circles?\b|circular|round holes?|dotted"),
    ("lattice", None, r"diamond lattice|criss-cross"),
    ("spiral", None, r"spiral|helix|helical|twist"),
    ("slices", None, r"slices?|sliced|slits?|thin slots?"),
    ("motif", "diamond", r"diamond|argyle|harlequin"),
    ("voronoi", None, r"voronoi|web-like|kaleidoscope"),
    ("bubbles", None, r"bubble"),
    ("perforated", "leaf", r"leaf|ogee|moorish|pointed oval"),
    ("organic", None, r"organic|parametric|curving open struts|flowing curved lattice"),
    ("slots", None, r"slotted"),
    ("slats", None, r"slats?|slatted|vertical slots?"),
    ("grid", None, r"grid|waffle|square cut"),
    ("lattice", None, r"lattice|\bmesh\b"),
]


def parse(prompt):
    """Prompt -> dict(kind, shape, target, density, partial) or None when it asks for no hole pattern."""
    p = prompt.lower()
    if re.search(NOT_HOLES, p) or not re.search(HOLE_WORDS, p):
        return None
    if re.search(RELIEF_WORDS, p) and not re.search(STRICT_HOLES, p):   # "honeycomb textured", "lattice relief"
        return None
    for kind, shape, rx in SHAPES:
        if re.search(rx, p):
            break
    else:
        kind, shape = "motif", None          # holes asked for, no shape named: let the model's pattern pick one
    dens = "fine" if re.search(r"\b(fine|dense|small|intricate|tiny|many)\b", p) else \
        "bold" if re.search(r"\b(large|bold|big|chunky|wide)\b", p) else None
    if kind == "slices":
        shape = "h" if re.search(r"horizontal|across|ring", p) else "d" if re.search(r"diagonal|slant|angled|oblique", p) else "v"
    return dict(kind=kind, shape=shape, target="cage" if "cage" in p else "wall", density=dens,
                partial=bool(re.search(r"swoosh|partly|partial|one side", p)))


@contextlib.contextmanager
def grid(res):
    """Temporarily run vasegen's pattern code on a res-times finer (theta, z) grid. Feature sizes (PX, T_FEAT)
    stay in map units, so struts keep their printable width."""
    keep = {k: getattr(V, k) for k in ("Z", "T", "ZS", "TH", "TT", "ZZ")}
    Z, T = V.Z * res, V.T * res
    V.Z, V.T = Z, T
    V.ZS = np.linspace(0.0, 1.0, Z); V.TH = np.linspace(0.0, 2 * np.pi, T, endpoint=False)
    V.TT, V.ZZ = np.meshgrid(V.TH, V.ZS)
    try:
        yield
    finally:
        for k, v in keep.items():
            setattr(V, k, v)


def _up(a, res):
    """Bilinear upsample of a (Z, T) map to the fine grid (theta periodic)."""
    Z, T = a.shape
    zi = np.linspace(0, Z - 1, Z * res); ti = np.arange(T * res) / res
    ZI, TI = np.meshgrid(zi, ti, indexing="ij")
    return map_coordinates(a.astype(np.float64), [ZI, TI], order=1, mode="grid-wrap")


def _band(open_frac, lo=0.03):
    """First/last row (in z) where the model opened more than `lo` of the circumference."""
    rows = np.where(open_frac > lo)[0]
    if len(rows) < 3:
        return None
    return rows[0] / (len(open_frac) - 1), rows[-1] / (len(open_frac) - 1)


def _n_cells(spec, holes, r):
    """Cells around: from the words (fine / bold), else the period of the model's own holes (at least 7)."""
    nmax = max(4, int(2 * np.pi * np.median(r) / (9 * V.PX)))
    nmin = 8 if spec["kind"] in ("organic", "lattice") else 7
    if spec["density"] == "fine":
        return int(np.clip(16, 5, nmax))
    if spec["density"] == "bold":
        return int(np.clip(6, 4, nmax))
    if holes is not None and holes.sum() > 20:
        k, c = _spec_k(holes, 4, 24)
        if c > 0.3:
            return int(np.clip(k, min(nmin, nmax), nmax))
    return int(np.clip(10, min(nmin, nmax), nmax))


def _pattern(spec, r_lo, n, zb, zt, res, seed):
    """Fine-grid wall mask (1 = wall) with the requested holes in the band zb..zt."""
    rng = np.random.default_rng(seed)
    r_hi = np.interp(np.linspace(0, 1, V.Z * res), V.ZS, r_lo)
    kind, shape = spec["kind"], spec["shape"]
    if kind in ("slices", "spiral"):
        with grid(res):
            return _slits(kind, shape, spec["density"], r_hi, zb, zt, rng)
    with grid(res):
        if kind == "motif":
            m, _ = V.motif_mask(rng, r_hi, shape=shape or V.MOTIFS[seed % len(V.MOTIFS)], n=n)
            band = (V.ZZ > zb) & (V.ZZ < zt)
            soft = np.clip(np.minimum(V.ZZ - zb, zt - V.ZZ) / (2 * V.PX), 0, 1)
            m = 1 - (1 - m) * soft * band
            if spec["partial"]:
                th0 = rng.uniform(0, 2 * np.pi); ph = np.angle(np.exp(1j * (V.TT - th0 - 2 * np.pi * 0.4 * V.ZZ)))
                m = 1 - (1 - m) * np.clip(0.5 + (1.8 - np.abs(ph)) / (2 * np.pi / V.T_FEAT * 1.5), 0, 1)
        else:
            m, _, _, _ = V.openwork(rng, kind, r_hi, zb=zb, zt=zt, partial=spec["partial"],
                                    n=n if kind in ("lattice", "organic", "grid", "slots", "slats") else None,
                                    pshape=shape if kind == "perforated" else None)
    return m


def _slits(kind, orient, density, r_hi, zb, zt, rng):
    """Function-drawn repeated slits on the fine grid (1 = wall), in true arc-length units so every slit and
    strut keeps a printable width (slit >= ~2.4 mm, strut >= ~4 mm on a 200 mm vase).
      slices v: tiers of thin vertical slits, alternate tiers offset half a step (brick stagger)
      slices d: the same, leaning ~30 degrees
      slices h: rows of short horizontal slits with bridges, staggered row to row
      spiral  : thin helical slots twisting up the band; the ribbons between them join the solid rings
    """
    TT, ZZ, PX = V.TT, V.ZZ, V.PX
    r = r_hi[:, None]
    pitch = {"fine": 0.032, "bold": 0.065}.get(density, 0.045)     # slit-to-slit step along the wall
    hw = 0.006 if kind == "slices" else 0.008                       # half width of a slit
    rmin = 0.6 * float(np.median(r_hi[int(zb * len(r_hi)):int(zt * len(r_hi)) + 1]))
    rb = max(rmin, 1e-3)
    n = int(np.clip(round(2 * np.pi * rb / pitch), 6, 64))
    H = zt - zb; m = 1.5 * PX                                       # margin at band ends
    def wall(d):                                                    # d: distance outside the slit (height units)
        return np.clip(0.5 + d / PX, 0, 1)
    if kind == "spiral":
        tw = rng.choice([0.35, 0.5, 0.65]) * (1 if rng.random() < 0.5 else -1)   # turns over the band
        ph = (n * TT / (2 * np.pi) - n * tw * (ZZ - zb) / H) % 1.0 - 0.5
        P = 2 * np.pi * r / n
        slope = 2 * np.pi * r * abs(tw) / H
        dperp = np.abs(ph) * P / np.sqrt(1 + slope ** 2)
        zo = np.maximum(np.maximum(zb + m - ZZ, ZZ - (zt - m)), 0)
        hole_ok = (2 * np.pi * r / n) / np.sqrt(1 + slope ** 2) - 2 * hw > 3 * PX   # strut wide enough here
        return np.where(hole_ok, wall(np.sqrt(dperp ** 2 + zo ** 2) - hw), 1.0)
    if orient == "h":
        rows = max(2, int(H / (pitch * 0.8)))
        zc = zb + m + (np.arange(rows) + 0.5) * (H - 2 * m) / rows
        nseg = max(3, n // 4)                                       # slits per row
        out = np.ones_like(TT)
        for k, z0 in enumerate(zc):
            ph = (nseg * TT / (2 * np.pi) + 0.5 * (k % 2)) % 1.0 - 0.5
            L = 2 * np.pi * r / nseg
            half = 0.5 * L - 0.5 * max(0.03, 0.25 * L.min())           # bridge between slits
            dx = np.maximum(np.abs(ph) * L - half + hw, 0)
            out = np.minimum(out, wall(np.sqrt(dx ** 2 + (ZZ - z0) ** 2) - hw))
        return out
    tiers = max(1, int(round(H / 0.22))); g = 0.03
    th = (H - 2 * m - (tiers - 1) * g) / tiers
    lean = np.tan(np.radians(30)) if orient == "d" else 0.0
    out = np.ones_like(TT)
    for k in range(tiers):
        a = zb + m + k * (th + g); b = a + th
        ph = (n * TT / (2 * np.pi) + 0.5 * (k % 2) - n * lean * (ZZ - a) / (2 * np.pi * rb)) % 1.0 - 0.5
        P = 2 * np.pi * r / n
        dx = np.abs(ph) * P / np.sqrt(1 + lean ** 2)
        zo = np.maximum(np.maximum(a + hw - ZZ, ZZ - (b - hw)), 0)
        hole_ok = P / np.sqrt(1 + lean ** 2) - 2 * hw > 3 * PX
        out = np.minimum(out, np.where(hole_ok, wall(np.sqrt(dx ** 2 + zo ** 2) - hw), 1.0))
    return out


def _rim(M):
    """Fine-grid rim mask from the model's (symmetrized) mask: whatever is open from the top down stays open."""
    Z, T = M.shape
    op = M < 0.5
    depth = np.zeros(T)
    for j in range(T):
        col = op[::-1, j]
        depth[j] = np.argmin(col) if not col.all() else Z
    return depth / (Z - 1)                          # open height from the top, per column


def program(x, prompt, res=4, seed=0):
    """Returns (x with clean low-res masks, hires dict for to_mesh, spec) -- or (x, None, None) if the prompt
    asks for no hole pattern."""
    spec = parse(prompt)
    if spec is None or x.shape[0] < 5:
        return x, None, None
    x = x.copy()
    R = np.clip(x[0], V.R_MIN, V.R_MAX)
    r = R.mean(1)
    Zr = V.Z * res
    zz_hi = np.linspace(0, 1, Zr)[:, None]
    depth = _rim(x[4])
    depth_hi = np.interp(np.arange(V.T * res) / res, np.arange(V.T + 1), np.r_[depth, depth[0]])
    rim_hi = np.clip(0.5 + ((1 - depth_hi)[None, :] - zz_hi) / V.PX, 0, 1) if depth.max() > 0 else np.ones((Zr, V.T * res))
    hires = {}
    if spec["target"] == "cage" and x.shape[0] >= 10:
        Ms = x[9]; S = np.clip(x[8], 0, 1) * V.S_SCALE
        cov = (Ms > 0.5).mean(1)
        if cov.max() < 0.5:                         # model drew no cage: add one around the body
            zb, zt = 0.12, 0.85
            env = np.clip((V.ZZ - zb) / 0.06, 0, 1) * np.clip((zt - V.ZZ) / 0.06, 0, 1)
            h = 0.05
            S = h * env ** 0.7; Ms = (env > 0).astype(float) * V._soft(np.minimum(V.ZZ - zb, zt - V.ZZ) + V.PX)
            x[8] = np.clip(S / V.S_SCALE, 0, 1)
            cov = (Ms > 0.5).mean(1)
        rows = np.where(cov > 0.6)[0]
        zb, zt = rows[0] / (V.Z - 1), rows[-1] / (V.Z - 1)
        if zt - zb < 0.3:
            zc = (zb + zt) / 2; zb, zt = max(0.06, zc - 0.2), min(0.92, zc + 0.2)
        ring = 0.05 * (zt - zb) + 2 * V.PX         # solid attachment rings top and bottom
        hS = float(np.clip(np.median(S[rows][Ms[rows] > 0.5]) if (Ms[rows] > 0.5).any() else 0.05, 0.03, 0.08))
        env = np.clip((V.ZZ - zb) / 0.06, 0, 1) * np.clip((zt - V.ZZ) / 0.06, 0, 1)
        S = hS * env ** 0.7
        S = np.minimum(S, V.R_MAX - R).clip(0)
        x[8] = np.clip(S / V.S_SCALE, 0, 1)
        Ms = V._soft(np.minimum(V.ZZ - zb, zt - V.ZZ) + V.PX)
        n = _n_cells(spec, None, r + hS)
        pat = _pattern(spec, r + hS, n, zb + ring, zt - ring, res, seed)
        Ms_hi = np.minimum(_up(Ms, res), pat)
        x[9] = Ms_hi[::res, ::res]
        hires["Mh"] = Ms_hi
        x[4] = np.minimum(x[4], 1.0)                # wall holes untouched for a cage prompt
        return x, hires, dict(spec, n=n, zb=zb, zt=zt)
    M = x[4]
    rimrows = (V.ZZ > 1 - depth[None, :] - 2 * V.PX)
    holes = ((M < 0.5) & ~rimrows).astype(float)
    b = _band(holes.mean(1))
    if b is None:                                   # model made no holes: open the middle of the body
        zb, zt = 0.15, 0.8
    else:
        zb, zt = max(b[0] - V.PX, 0.06), min(b[1] + V.PX, 0.94)
    zt = min(zt, 1 - depth.max() - 4 * V.PX) if depth.max() > 0 else zt
    top = 1 - depth.max() - 4 * V.PX if depth.max() > 0 else 0.94
    if zt - zb < 0.3:                               # at least a few rows of the pattern
        zc = (zb + zt) / 2; h = 0.17
        zb, zt = max(0.06, zc - h), min(top, zc + h)
        if zt - zb < 0.3:
            zb = max(0.06, zt - 0.34)
    n = _n_cells(spec, holes, r)
    pat = _pattern(spec, r, n, zb, zt, res, seed)
    M_hi = np.minimum(pat, rim_hi)
    if not V.connected(M_hi[::res, ::res]):         # struts too thin for this vase: fall back to the model's mask
        return x, None, dict(spec, n=n, zb=zb, zt=zt, fallback=True)
    x[4] = M_hi[::res, ::res]
    hires["M"] = M_hi
    return x, hires, dict(spec, n=n, zb=zb, zt=zt)


def solid(x):
    """No holes: fill every opening in the wall below the rim. Cuts that are open from the top down
    (petal, zigzag and slanted rims) are kept; outer shells (cages, wraps) are left as they are."""
    if x.shape[0] < 5:
        return x
    x = x.copy(); M = x[4]
    Z = M.shape[0]
    depth = _rim(M)                                   # open height from the top, per column
    zz = np.arange(Z)[:, None] / (Z - 1)
    x[4] = np.where(zz > 1 - depth[None, :] + 0.5 / (Z - 1), 0.0, 1.0).astype(x.dtype)
    return x
