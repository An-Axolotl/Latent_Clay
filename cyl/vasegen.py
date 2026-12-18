"""Procedural vase generator in cylinder-map form.

A vase is a 4 x Z x T map on the cylinder (rows = height z in [0, 1], columns = angle theta):
  channel 0: outer radius R(theta, z) in units of the vase height
  channels 1-3: surface colour (RGB, 0..1)
Each sample also gets a caption built from the attributes that produced it.
"""
import re
import numpy as np
from scipy.interpolate import PchipInterpolator

Z, T = 128, 128
ZS = np.linspace(0.0, 1.0, Z)
TH = np.linspace(0.0, 2 * np.pi, T, endpoint=False)
TT, ZZ = np.meshgrid(TH, ZS)  # (Z, T)

R_MIN, R_MAX = 0.03, 0.60


def pick(rng, xs):
    return xs[rng.integers(len(xs))]


# ---------------------------------------------------------------- noise on the cylinder
def fbm(rng, p, n=40, f0=1.5, f1=12.0, beta=1.0):
    """Seamless fractal noise: sum of random plane waves over 3D points p (..., 3)."""
    freqs = np.exp(rng.uniform(np.log(f0), np.log(f1), n))
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    w = dirs * freqs[:, None]
    ph = rng.uniform(0, 2 * np.pi, n)
    amp = freqs ** (-beta)
    out = np.sin(p @ w.T + ph) @ amp
    return out / (np.sqrt((amp ** 2).sum() / 2) + 1e-9)


def cyl_points(R=None, scale=1.0):
    r = 0.3 if R is None else R
    return np.stack([r * np.cos(TT), r * np.sin(TT), ZZ], -1) * scale


# ---------------------------------------------------------------- historical forms (Greek, Roman, Chinese)
# Each returns PCHIP control points (z, r) from a uniform sampler u(lo, hi). Radii in vase heights.
def _amphora(u):
    f, b, n, zb = u(0.06, 0.09), u(0.22, 0.30), u(0.07, 0.11), u(0.42, 0.55)
    return [(0, f * 1.4), (0.04, f), (0.15, b * 0.6), (zb, b), (0.72, b * 0.72), (0.8, n), (0.94, n * 0.95), (1, n * u(1.25, 1.5))]
def _hydria(u):
    f, b, n = u(0.08, 0.11), u(0.26, 0.33), u(0.07, 0.10)
    return [(0, f * 1.35), (0.05, f), (0.3, b * 0.85), (u(0.52, 0.6), b), (0.7, b * 0.78), (0.78, n), (0.93, n), (1, n * u(1.4, 1.7))]
def _krater_calyx(u):
    f, b = u(0.10, 0.14), u(0.42, 0.54)
    return [(0, f * 1.6), (0.05, f * 1.2), (0.12, f * 0.7), (0.2, f * 0.95), (0.42, b * 0.62), (0.75, b * 0.9), (1, b)]
def _krater_bell(u):
    f, b = u(0.10, 0.14), u(0.34, 0.44)
    return [(0, f * 1.5), (0.06, f), (0.12, f * 0.8), (0.28, b * 0.75), (0.62, b * 0.92), (1, b * u(1.05, 1.15))]
def _kantharos(u):
    f, s, b = u(0.10, 0.14), u(0.04, 0.06), u(0.27, 0.36)
    return [(0, f * 1.4), (0.04, f), (0.18, s), (0.36, s * 1.15), (0.46, b * 0.72), (0.7, b), (1, b * u(1.0, 1.12))]
def _skyphos(u):
    f, b = u(0.20, 0.26), u(0.40, 0.50)
    return [(0, f), (0.06, f * 1.05), (0.25, b * 0.85), (0.6, b * 0.98), (1, b)]
def _lekythos(u):
    f, b, n = u(0.08, 0.11), u(0.13, 0.18), u(0.035, 0.05); zs = u(0.52, 0.62)
    return [(0, f * 1.35), (0.05, f * 0.9), (0.1, b * 0.92), (zs, b), (zs + 0.06, b * 0.9), (zs + 0.1, n * 1.4),
            (zs + 0.13, n), (0.86, n), (0.9, n * 1.9), (1, n * 1.6)]
def _oinochoe(u):
    f, b, n = u(0.09, 0.12), u(0.22, 0.29), u(0.07, 0.10)
    return [(0, f * 1.25), (0.05, f), (u(0.32, 0.42), b), (0.6, b * 0.82), (0.72, n), (0.88, n * 1.1), (1, n * u(1.5, 1.8))]
def _pelike(u):
    f, b, n = u(0.12, 0.16), u(0.26, 0.32), u(0.10, 0.13)
    return [(0, f * 1.3), (0.04, f * 1.1), (u(0.22, 0.3), b), (0.5, b * 0.86), (0.72, n * 1.12), (0.88, n), (1, n * u(1.3, 1.5))]
def _stamnos(u):
    f, b, n = u(0.12, 0.16), u(0.32, 0.40), u(0.12, 0.16)
    return [(0, f * 1.2), (0.05, f), (0.18, b * 0.75), (u(0.5, 0.6), b), (0.76, b * 0.72), (0.86, n), (1, n * 1.05)]
def _loutrophoros(u):
    f, b, n = u(0.07, 0.10), u(0.14, 0.19), u(0.04, 0.06)
    return [(0, f * 1.4), (0.04, f), (0.12, b * 0.7), (0.28, b), (0.42, n * 1.35), (0.5, n), (0.9, n * 1.1), (1, n * u(1.8, 2.3))]
def _aryballos(u):
    b, n = u(0.30, 0.40), u(0.06, 0.09)
    return [(0, b * 0.35), (0.38, b), (0.72, b * 0.7), (0.84, n), (0.9, n), (0.94, n * 2.3), (1, n * 2.3)]
def _unguentarium(u):
    f, b, n = u(0.06, 0.09), u(0.12, 0.20), u(0.03, 0.045)
    return [(0, f * 1.3), (0.05, f), (0.2, b), (0.34, b * 0.7), (0.45, n), (0.95, n * 0.9), (1, n * 1.6)]
def _roman_amphora(u):
    b, n = u(0.16, 0.22), u(0.05, 0.075)
    return [(0, 0.035), (0.08, b * 0.35), (u(0.38, 0.45), b), (0.65, b * 0.95), (0.75, n), (0.95, n), (1, n * 1.25)]
def _olla(u):
    b = u(0.38, 0.48); n = b * u(0.65, 0.8)
    return [(0, b * 0.6), (u(0.38, 0.48), b), (0.8, b * 0.86), (0.88, n), (1, n * u(1.08, 1.18))]
def _meiping(u):
    f, b, n = u(0.12, 0.16), u(0.25, 0.32), u(0.05, 0.07)
    return [(0, f), (0.15, f * 1.05), (0.55, b * 0.82), (u(0.74, 0.8), b), (0.88, b * 0.65), (0.92, n), (1, n * 1.15)]
def _yuhuchunping(u):
    f, b, n = u(0.11, 0.14), u(0.23, 0.30), u(0.05, 0.07)
    return [(0, f), (0.06, b * 0.75), (u(0.22, 0.3), b), (0.45, b * 0.62), (0.7, n), (0.85, n * 1.1), (1, n * u(2.3, 2.9))]
def _tianqiuping(u):
    f, b, n = u(0.14, 0.18), u(0.30, 0.38), u(0.06, 0.08)
    return [(0, f), (0.08, b * 0.7), (0.3, b), (0.5, b * 0.7), (0.56, n), (1, n * 1.05)]
def _gu(u):
    f, w, m, t = u(0.15, 0.2), u(0.08, 0.11), u(0.12, 0.16), u(0.26, 0.34)
    return [(0, f), (0.22, w * 1.1), (0.36, m), (0.5, w * 1.1), (0.65, w), (1, t)]
def _suantouping(u):
    f, b, n = u(0.12, 0.16), u(0.24, 0.30), u(0.04, 0.06)
    return [(0, f), (0.25, b), (0.45, b * 0.68), (0.6, n), (0.8, n), (0.9, n * 1.7), (0.97, n * 1.35), (1, n * 1.0)]
def _rouleau(u):
    b, n = u(0.16, 0.22), u(0.06, 0.08)
    return [(0, b * 0.95), (0.6, b), (0.64, b * 0.95), (0.68, n * 1.2), (0.7, n), (0.92, n), (0.95, n * 1.8), (1, n * 1.9)]
def _moon_flask(u):
    f, b, n = u(0.12, 0.16), u(0.34, 0.44), u(0.06, 0.08)
    return [(0, f), (0.1, b * 0.7), (0.45, b), (0.8, b * 0.68), (0.86, n), (1, n * 1.25)]
def _baluster(u):
    f, b, n = u(0.12, 0.15), u(0.24, 0.30), u(0.09, 0.12)
    return [(0, f), (0.1, f * 1.2), (u(0.4, 0.5), b), (0.7, b * 0.72), (0.82, n), (0.9, n * 0.95), (1, n * u(1.3, 1.5))]
def _phoenix_tail(u):
    f, b, n = u(0.16, 0.2), u(0.18, 0.24), u(0.08, 0.1)
    return [(0, f * 1.3), (0.22, f), (0.4, b), (0.55, b * 0.6), (0.7, n), (1, n * u(2.4, 3.0))]
def _cong(u):
    b = u(0.14, 0.2); c = b * u(0.75, 0.9)
    return [(0, c), (0.06, c), (0.08, b), (0.92, b * u(0.9, 1.0)), (0.94, c), (1, c)]
def _fanghu(u):
    f, b, n = u(0.13, 0.17), u(0.22, 0.28), u(0.12, 0.15)
    return [(0, f), (0.08, f), (0.45, b), (0.72, n * 1.05), (0.9, n), (1, n * 1.15)]


HIST_PROFILES = {
    "amphora": _amphora, "hydria": _hydria, "krater_calyx": _krater_calyx, "krater_bell": _krater_bell,
    "kantharos": _kantharos, "skyphos": _skyphos, "lekythos": _lekythos, "oinochoe": _oinochoe, "pelike": _pelike,
    "stamnos": _stamnos, "loutrophoros": _loutrophoros, "aryballos": _aryballos, "unguentarium": _unguentarium,
    "roman_amphora": _roman_amphora, "olla": _olla,
    "meiping": _meiping, "yuhuchunping": _yuhuchunping, "tianqiuping": _tianqiuping, "gu": _gu,
    "suantouping": _suantouping, "rouleau": _rouleau, "moon_flask": _moon_flask, "baluster": _baluster,
    "phoenix_tail": _phoenix_tail, "cong": _cong, "fanghu": _fanghu,
}
GREEK = ["amphora", "hydria", "krater_calyx", "krater_bell", "kantharos", "skyphos", "lekythos", "oinochoe",
         "pelike", "stamnos", "loutrophoros", "aryballos"]
ROMAN = ["unguentarium", "roman_amphora", "olla"]
CHINESE = ["meiping", "yuhuchunping", "tianqiuping", "gu", "suantouping", "rouleau", "moon_flask", "baluster",
           "phoenix_tail", "cong", "fanghu"]
# handles per form: list of (kind, count) options; kinds: vertical (neck to shoulder), horizontal (loop on the
# body), back (one vertical handle opposite a spout), lug (small shoulder loops), tall (rim to lower bowl)
FORM_HANDLES = {
    "amphora": [("vertical", 2)], "hydria": [("hydria", 3)], "krater_calyx": [("horizontal", 2)],
    "krater_bell": [("horizontal", 2)], "kantharos": [("tall", 2)], "skyphos": [("horizontal", 2)],
    "lekythos": [("vertical", 1)], "oinochoe": [("vertical", 1)], "pelike": [("vertical", 2)],
    "stamnos": [("horizontal", 2)], "loutrophoros": [("vertical", 2)], "aryballos": [("vertical", 1), (None, 0)],
    "unguentarium": [(None, 0)], "roman_amphora": [("vertical", 2)], "olla": [("lug", 2), (None, 0)],
    "moon_flask": [("vertical", 2)], "ginger_jar": [("lug", 4), (None, 0), (None, 0)], "baluster": [(None, 0), ("lug", 2)],
    "fanghu": [("lug", 2), (None, 0)], "tianqiuping": [(None, 0)], "meiping": [(None, 0)], "yuhuchunping": [(None, 0)],
    "gu": [(None, 0)], "suantouping": [(None, 0)], "rouleau": [(None, 0)], "phoenix_tail": [(None, 0)], "cong": [(None, 0)],
}


# ---------------------------------------------------------------- profiles r(z)
def profile(rng, fam):
    u = rng.uniform
    if fam == "cylinder":
        r = u(0.14, 0.26); t = u(-0.03, 0.03)
        pts = [(0, r - t), (0.5, r), (1, r + t)]
    elif fam == "slender":
        r = u(0.08, 0.14)
        pts = [(0, r * u(1.0, 1.4)), (u(0.25, 0.6), r * u(0.95, 1.25)), (0.85, r * u(0.8, 1.0)), (1, r * u(0.85, 1.2))]
    elif fam == "bulbous":
        b = u(0.33, 0.48); zb = u(0.3, 0.45); n = u(0.06, 0.11)
        pts = [(0, b * u(0.35, 0.55)), (zb * 0.5, b * 0.9), (zb, b), (u(0.62, 0.7), b * 0.6),
               (u(0.78, 0.84), n), (1, n * u(1.1, 1.6))]
    elif fam == "bottle":
        b = u(0.18, 0.28); zs = u(0.45, 0.6); n = u(0.04, 0.07)
        pts = [(0, b * u(0.9, 1.0)), (zs * 0.6, b), (zs, b * 0.97), (zs + 0.12, n * 1.4), (zs + 0.18, n), (1, n * u(1.0, 1.3))]
    elif fam == "flared":
        base = u(0.12, 0.18); w = u(0.06, 0.10); zw = u(0.3, 0.5); top = u(0.28, 0.42)
        pts = [(0, base), (zw * 0.4, base * 0.9), (zw, w), (zw + (1 - zw) * 0.6, w + (top - w) * 0.35), (1, top)]
    elif fam == "heavy_bottomed":
        b = u(0.30, 0.40); zb = u(0.12, 0.2); n = u(0.08, 0.12); zn = u(0.5, 0.62); top = u(0.18, 0.28)
        pts = [(0, b * u(0.8, 0.9)), (zb, b), (zb + 0.12, b * 0.75), (zn, n), (zn + (1 - zn) * 0.55, n * 1.3), (1, top)]
    elif fam == "urn":
        f = u(0.10, 0.15); s = u(0.30, 0.40); zs = u(0.55, 0.68); n = u(0.10, 0.15)
        pts = [(0, f * 1.2), (0.06, f), (0.18, s * 0.7), (zs, s), (zs + 0.18, n), (0.92, n * 0.95), (1, n * u(1.3, 1.7))]
    elif fam == "tapered":
        a = u(0.08, 0.14); b = u(0.24, 0.36)
        if rng.random() < 0.5: a, b = b, a
        pts = [(0, a), (0.5, (a + b) / 2 + u(-0.02, 0.02)), (1, b)]
    elif fam == "hourglass":
        e = u(0.2, 0.3); w = u(0.08, 0.13)
        pts = [(0, e), (0.2, e * 0.9), (0.5, w), (0.8, e * 0.9), (1, e)]
    elif fam == "teardrop":   # low belly, long tapering neck, small flared lip (spiral ref, collage)
        b = u(0.20, 0.30); zb = u(0.22, 0.35); n = u(0.04, 0.07)
        pts = [(0, b * u(0.55, 0.75)), (zb, b), (zb + u(0.18, 0.25), b * 0.62), (u(0.75, 0.82), n * 1.05),
               (0.95, n), (1, n * u(1.2, 1.6))]
    elif fam == "ovoid":       # egg, short neck
        b = u(0.24, 0.34); zb = u(0.45, 0.58); n = u(0.08, 0.14)
        pts = [(0, b * u(0.45, 0.6)), (zb * 0.5, b * 0.9), (zb, b), (0.86, n * 1.2), (0.93, n), (1, n * u(1.05, 1.4))]
    elif fam == "gourd":       # double bulb
        b = u(0.24, 0.32); b2 = b * u(0.45, 0.65); w = b2 * u(0.55, 0.75)
        pts = [(0, b * 0.6), (0.22, b), (0.45, w), (0.62, b2), (0.82, w * 0.8), (1, w * u(0.8, 1.1))]
    elif fam == "pear":        # wide low, smooth taper to neck
        b = u(0.25, 0.33); n = u(0.07, 0.11)
        pts = [(0, b * 0.7), (0.25, b), (0.55, b * 0.6), (0.85, n), (1, n * u(1.1, 1.5))]
    elif fam == "ginger_jar":  # round high shoulder, short wide neck
        b = u(0.32, 0.40); n = b * u(0.4, 0.55)
        pts = [(0, b * 0.65), (0.35, b * 0.98), (0.6, b), (0.8, b * 0.75), (0.86, n), (1, n)]
    elif fam == "barrel":
        b = u(0.18, 0.28); e = b * u(0.75, 0.88)
        pts = [(0, e), (0.5, b), (0.94, e), (1, e * u(0.7, 0.85))]
    elif fam == "pebble":      # flat oval disc, small mouth (rock vase); ellipse applied in sample()
        b = u(0.30, 0.42); zb = u(0.42, 0.55)
        pts = [(0, b * 0.35), (zb * 0.35, b * 0.85), (zb, b), (zb + (1 - zb) * 0.55, b * 0.8), (1, b * u(0.25, 0.4))]
    elif fam == "shouldered":  # wide shoulder near top, small foot, short neck (squat jar in flared ref)
        b = u(0.38, 0.52); n = b * u(0.35, 0.5); zs = u(0.45, 0.6)
        pts = [(0, b * u(0.5, 0.65)), (zs, b), (zs + 0.2, b * 0.7), (0.88, n), (1, n * u(1.0, 1.15))]
    elif fam == "tulip":       # narrow foot, round bulb, slight waist, petals flaring out at the top
        f = u(0.10, 0.15); b = u(0.26, 0.34); w = b * u(0.78, 0.9); top = b * u(0.95, 1.2)
        pts = [(0, f * 1.15), (0.06, f), (0.18, b * 0.75), (u(0.38, 0.5), b), (0.78, w), (1, top)]
    elif fam == "orb":         # sphere with a small mouth
        b = u(0.38, 0.5); mo = u(0.04, 0.08)
        zz = np.linspace(0, 1, 9)
        rr = b * np.sqrt(np.clip(1 - (2 * zz - 1) ** 2, 0, 1)) ** 0.9
        rr[0] = b * u(0.3, 0.45); rr[-1] = mo
        pts = list(zip(zz, np.maximum(rr, mo)))
    elif fam == "bell":        # wide open bottom, conical solid top
        b = u(0.32, 0.42); n = u(0.06, 0.1)
        pts = [(0, b * u(0.85, 0.95)), (0.2, b), (0.45, b * 0.88), (0.75, b * 0.45), (0.92, n * 1.1), (1, n)]
    elif fam == "calla":       # narrow stem tube that the folds grow out of
        r0 = u(0.06, 0.1)
        pts = [(0, r0 * u(1.2, 1.6)), (0.15, r0), (0.6, r0 * u(1.0, 1.3)), (1, r0 * u(1.2, 1.6))]
    elif fam == "stacked":     # stacked double cones, zigzag silhouette
        k = int(rng.integers(2, 5)); lo = u(0.06, 0.1); hi = u(0.16, 0.26)
        zz = np.linspace(0, 1, 2 * k + 1)
        rr = np.where(np.arange(2 * k + 1) % 2 == 0, lo, hi) * (1 + u(-0.1, 0.1, 2 * k + 1))
        if rng.random() < 0.5: rr = rr[::-1] * 0 + np.where(np.arange(2 * k + 1) % 2 == 0, hi, lo)
        return np.interp(ZS, zz, rr)
    elif fam == "squat":
        b = u(0.48, 0.58); n = u(0.10, 0.2)
        pts = [(0, b * 0.6), (0.3, b), (0.55, b * 0.92), (0.85, n * 1.2), (1, n)]
    elif fam == "lantern":     # straight-sided origami lantern: sharp kink(s), piecewise linear
        v = pick(rng, ["squat", "barrel", "tall"])
        if v == "squat":
            b = u(0.40, 0.52); zz = [0, u(0.35, 0.55), 1]; rr = [b * u(0.6, 0.8), b, b * u(0.45, 0.6)]
        elif v == "barrel":
            b = u(0.30, 0.40); zz = [0, u(0.45, 0.65), 1]; rr = [b * u(0.7, 0.85), b, b * u(0.8, 0.95)]
        else:
            b = u(0.22, 0.30); zz = [0, u(0.2, 0.35), 1]; rr = [b * u(0.75, 0.9), b * u(0.8, 0.95), b * u(1.05, 1.3)]
        return np.interp(ZS, zz, rr)
    elif fam == "slab":        # flat rectangular body (section set in sample) with a short round neck on top
        b = u(0.22, 0.40); zs = u(0.68, 0.84); n = u(0.06, 0.12) if rng.random() < 0.6 else u(0.12, 0.17)
        _STASH["slab_zs"] = zs
        return np.interp(ZS, [0, zs, zs + 0.025, 1], [b, b, n, n])
    elif fam in HIST_PROFILES:
        pts = HIST_PROFILES[fam](u)
    else:
        raise ValueError(fam)
    z, r = map(np.array, zip(*pts))
    # jitter interior control heights a little
    return PchipInterpolator(z, r)(ZS)


SHAPES = {
    "cylinder": ["cylindrical", "straight-sided", "cylinder", "column"],
    "slender": ["tall slender", "slim tall", "thin tall", "bud", "tall narrow"],
    "bulbous": ["bulbous", "round", "globe", "round-bellied", "moon"],
    "bottle": ["bottle", "narrow-necked bottle", "long-necked bottle", "bottle-shaped"],
    "flared": ["flared", "trumpet", "flaring", "trumpet-shaped flared"],
    "heavy_bottomed": ["flared heavy-bottomed", "heavy-bottomed", "bottom-heavy", "wide-based flared-neck", "heavy bottomed"],
    "urn": ["urn", "amphora", "classical urn", "shouldered urn"],
    "tapered": ["tapered", "conical", "tapering"],
    "hourglass": ["hourglass", "waisted", "pinched-waist"],
    "squat": ["squat", "short wide", "low round"],
    "stacked": ["stacked cone", "zigzag", "stacked geometric", "totem", "stacked bicone"],
    "calla": ["calla lily", "narrow-stem", "bouquet-holder", "flower-wrap"],
    "orb": ["orb", "sphere", "spherical", "globe orb"],
    "bell": ["bell", "bell-shaped", "cone-topped bell"],
    "tulip": ["tulip", "tulip-shaped", "flower bud", "blooming tulip"],
    "teardrop": ["teardrop", "long-necked teardrop", "onion", "bud bottle", "long neck"],
    "ovoid": ["ovoid", "egg-shaped", "oval"],
    "gourd": ["gourd", "double gourd", "calabash"],
    "pear": ["pear-shaped", "pear", "bulb"],
    "ginger_jar": ["ginger jar", "round shouldered jar", "wide-mouthed jar"],
    "barrel": ["barrel", "barrel-shaped", "drum"],
    "pebble": ["flat pebble", "flat oval", "flattened disc", "pebble-shaped", "flat"],
    "shouldered": ["wide-shouldered", "shouldered", "squat shouldered", "broad-shouldered"],
    "lantern": ["lantern", "angular lantern", "geometric lantern", "angular", "sharp-waisted"],
    "slab": ["flat rectangular", "rectangular slab", "flat square", "rectangular", "flat box", "modern rectangular"],
}
SHAPES.update({
    "amphora": ["amphora", "Greek amphora", "ancient Greek amphora", "neck amphora", "two-handled amphora"],
    "hydria": ["hydria", "Greek hydria", "three-handled water jar", "ancient Greek hydria"],
    "krater_calyx": ["calyx krater", "Greek calyx krater", "krater", "wide mixing bowl krater"],
    "krater_bell": ["bell krater", "Greek bell krater", "krater"],
    "kantharos": ["kantharos", "Greek kantharos", "stemmed drinking cup with tall handles"],
    "skyphos": ["skyphos", "Greek skyphos", "deep two-handled cup"],
    "lekythos": ["lekythos", "Greek lekythos", "oil flask with a single handle"],
    "oinochoe": ["oinochoe", "Greek oinochoe", "wine jug with a trefoil mouth", "trefoil-mouthed jug"],
    "pelike": ["pelike", "Greek pelike", "sagging-belly two-handled jar"],
    "stamnos": ["stamnos", "Greek stamnos", "wide-shouldered storage jar"],
    "loutrophoros": ["loutrophoros", "Greek loutrophoros", "tall-necked ceremonial vase"],
    "aryballos": ["aryballos", "Greek aryballos", "round oil flask"],
    "unguentarium": ["unguentarium", "Roman unguentarium", "Roman perfume bottle"],
    "roman_amphora": ["Roman amphora", "Roman transport amphora", "pointed-base amphora"],
    "olla": ["olla", "Roman olla", "Roman cooking pot"],
    "meiping": ["meiping", "Chinese meiping", "plum vase", "Chinese plum blossom vase"],
    "yuhuchunping": ["yuhuchunping", "Chinese pear-shaped vase", "Chinese yuhuchun bottle", "pear-shaped bottle with a flared mouth"],
    "tianqiuping": ["tianqiuping", "Chinese globular vase", "Chinese bottle vase with a tall neck"],
    "gu": ["gu", "Chinese gu vase", "trumpet beaker", "Chinese beaker vase"],
    "suantouping": ["garlic-head vase", "Chinese garlic-mouth bottle", "suantouping"],
    "rouleau": ["rouleau vase", "Chinese rouleau", "Kangxi rouleau vase"],
    "moon_flask": ["moon flask", "Chinese moon flask", "bianhu", "pilgrim flask"],
    "baluster": ["baluster vase", "Chinese baluster vase", "Chinese porcelain vase"],
    "phoenix_tail": ["phoenix-tail vase", "Chinese phoenix-tail vase", "Chinese trumpet-necked vase"],
    "cong": ["cong vase", "Chinese cong", "square-section cong vase"],
    "fanghu": ["fanghu", "Chinese square vase", "square-section hu vase"],
})

# ---------------------------------------------------------------- surface modulation m(theta, z)
_STASH = {}
def ribs(theta, n, sharp):
    c = np.cos(n * theta)
    if sharp:
        return 1 - 2 * np.abs(np.sin(n * theta / 2))  # pointed ridges
    return c


def surface(rng, kind, r):
    u = rng.uniform
    fade = np.clip(ZZ / 0.06, 0, 1) * np.clip((1 - ZZ) / 0.05, 0, 1)
    if kind == "smooth":
        return np.zeros_like(TT)
    if kind in ("ribbed", "spiral", "soft_spiral"):
        n = int(rng.integers(12, 30)) if kind == "soft_spiral" else int(rng.integers(8, 40))
        sharp = kind == "ribbed" and rng.random() < 0.5
        a = u(0.025, 0.05) if kind == "soft_spiral" else u(0.02, 0.06)
        turns = 0.0 if kind == "ribbed" else u(0.4, 1.4) * pick(rng, [-1, 1])
        rel = (r / r.max())[:, None]
        neckfade = np.clip((rel - 0.3) / 0.35, 0, 1) if rng.random() < 0.6 else 1.0  # flutes fade up the neck
        return a * ribs(TT + 2 * np.pi * turns * ZZ, n, sharp) * (0.3 + 0.7 * fade) * neckfade
    if kind in ("faceted", "twisted_faceted"):
        n = int(rng.integers(5, 11))
        turns = 0.0 if kind == "faceted" else u(0.15, 0.5) * pick(rng, [-1, 1])
        th = TT + 2 * np.pi * turns * ZZ
        seg = 2 * np.pi / n
        poly = np.cos(np.pi / n) / np.cos((th % seg) - seg / 2)
        return (poly - poly.mean()) * 1.6
    if kind == "rough":  # natural rock / organic
        p = cyl_points(np.maximum(r, 0.15))
        return u(0.05, 0.10) * fbm(rng, p, f0=2, f1=9, beta=1.2) + 0.02 * fbm(rng, p, f0=10, f1=30)
    if kind == "carved":  # chiselled scallops: spherical dents in Voronoi cells (rock ref)
        p = cyl_points(np.maximum(r, 0.12)).reshape(-1, 3)
        n = int(rng.integers(40, 140))
        seeds = p[rng.choice(len(p), n, replace=False)]
        d = np.sqrt(((p[:, None] - seeds[None]) ** 2).sum(-1))
        d1 = np.sort(d, 1)[:, 0].reshape(TT.shape)
        cell = np.sqrt(2 * np.pi * 0.3 / n)
        return u(0.10, 0.22) * ((d1 / cell) ** 2 - ((d1 / cell) ** 2).mean())
    if kind == "throwing":  # fine horizontal wheel-thrown ridges
        k = u(14, 36)
        wob = 0.01 * fbm(rng, cyl_points(), f0=1, f1=4)
        return u(0.008, 0.02) * np.sin(2 * np.pi * k * (ZZ + wob)) * fade
    if kind == "fins":   # layered sweeping fins over part of the vase (3D-printed reference): bold and visible
        n = int(rng.integers(8, 20)); t = u(0.3, 0.9) * pick(rng, [-1, 1])
        th0 = u(0, 2 * np.pi); width = u(0.9, 1.8)
        ph = TT - th0 - 2 * np.pi * t * ZZ
        win = np.exp(-((np.angle(np.exp(1j * ph))) / width) ** 2) * np.clip((ZZ - 0.08) / 0.25, 0, 1) * np.clip((0.95 - ZZ) / 0.2, 0, 1)
        if rng.random() < 0.3:   # fins all around
            win = np.clip((ZZ - 0.08) / 0.25, 0, 1) * np.clip((0.95 - ZZ) / 0.2, 0, 1)
        return u(0.10, 0.20) * (0.5 + 0.5 * ribs(TT + 2 * np.pi * t * 1.6 * ZZ, n, True)) * win
    if kind == "lotus_panels":   # carved lotus-petal panels round the lower body (Chinese carved wares)
        n = int(rng.integers(8, 18)); z0 = u(0.05, 0.12); hgt = u(0.25, 0.45)
        s = np.angle(np.exp(1j * n * TT)) / np.pi                      # -1..1 across each petal
        tip = z0 + hgt * np.sqrt(np.clip(1 - s ** 2, 0, 1))            # rounded pointed petal outline
        inside = np.clip((tip - ZZ) / 0.015, 0, 1) * (ZZ > z0 - 0.02)
        return u(0.025, 0.05) * inside * (0.6 + 0.4 * np.cos(np.pi * s / 2))
    if kind == "gadroon":        # convex vertical lobes on the lower body (Greek / Roman)
        n = int(rng.integers(12, 30)); zt = u(0.3, 0.55)
        lob = np.abs(np.cos(n * TT / 2))
        return u(0.03, 0.06) * lob * np.clip((zt - ZZ) / 0.05, 0, 1) * np.clip(ZZ / 0.05, 0, 1)
    if kind == "folds":        # deep fabric / petal folds that flare out with height (thin-sheet print look)
        n = int(rng.integers(3, 7)); p = u(2.0, 6.0)
        ph = TT[None] * 0 + 0
        offs = np.sort(rng.uniform(0, 2 * np.pi, n)); amps = u(0.6, 1.0, n); twist = u(-0.15, 0.15)
        lobe = np.zeros_like(TT)
        for o, a in zip(offs, amps):
            d = np.angle(np.exp(1j * (TT - o - 2 * np.pi * twist * ZZ)))
            lobe = np.maximum(lobe, a * np.exp(-(d / u(0.25, 0.6)) ** 2) ** (p / 4))
        grow = np.clip((ZZ - u(0.05, 0.25)) / 0.75, 0, 1) ** u(0.8, 1.6)
        A = u(1.5, 4.0)
        _STASH["lobe"] = lobe
        return A * grow * lobe
    if kind == "lowpoly":      # flat triangular facets
        nt = int(rng.integers(4, 9)); nz = int(rng.integers(2, 6))
        J = rng.uniform(-0.12, 0.12, (nz + 1, nt))
        J[:, :] += 0.08 * (np.arange(nz + 1)[:, None] % 2) * pick(rng, [-1, 1])
        a = TT / (2 * np.pi) * nt; b = ZZ * nz
        i0 = np.floor(a).astype(int); j0 = np.minimum(np.floor(b).astype(int), nz - 1)
        fa = a - i0; fb = b - j0
        i1 = (i0 + 1) % nt; i0 = i0 % nt
        v00, v10, v01, v11 = J[j0, i0], J[j0, i1], J[j0 + 1, i0], J[j0 + 1, i1]
        low = fa + fb <= 1    # two triangles per cell -> each is linear in (theta, z)
        val = np.where(low, v00 + (v10 - v00) * fa + (v01 - v00) * fb,
                       v11 + (v01 - v11) * (1 - fa) + (v10 - v11) * (1 - fb))
        # chord flattening: facets as flat polygons around the axis
        seg = 2 * np.pi / nt
        poly = np.cos(np.pi / nt) / np.cos((TT % seg) - seg / 2)   # flat polygon sides between facet columns
        return val + poly - 1
    if kind == "star":         # spiky star cross-section, often twisted
        n = int(rng.integers(5, 10)); t = u(0, 0.6) * pick(rng, [-1, 1, 0])
        return u(0.12, 0.25) * ribs(TT + 2 * np.pi * t * ZZ, n, True) * (0.4 + 0.6 * fade)
    if kind == "hammered":
        return 0.015 * fbm(rng, cyl_points(np.maximum(r, 0.15)), f0=25, f1=45, beta=0.3) * (0.3 + 0.7 * fade)
    if kind == "wavy":
        n = int(rng.integers(3, 8)); k = u(1.5, 4)
        return u(0.04, 0.08) * np.sin(n * TT) * np.sin(2 * np.pi * k * ZZ) * fade
    if kind == "origami":      # accordion pleats whose ridges zigzag between fold rows -> diamond facets
        n = int(rng.integers(10, 26)); nr = pick(rng, [1, 2, 2, 3, 4]) * (1 if rng.random() < 0.8 else 0)
        z0 = u(0, 1)
        ph = 0.5 * np.abs(((nr * ZZ + z0) % 1) * 2 - 1) if nr else 0
        _STASH["origami"] = (n, nr, z0)
        tri = np.abs(((n * TT / (2 * np.pi) + ph) % 1) * 2 - 1)            # 0 at valleys, 1 at ridges
        return u(0.05, 0.10) * (tri - 0.5)
    if kind == "layered":      # overlapping flowing leaf lines (3D-printed layered texture): sawtooth steps
        n = int(rng.integers(8, 22)); t = u(0.2, 0.8) * pick(rng, [-1, 1]); a = u(0.3, 1.2); f = u(0.6, 1.8)
        phi = n * (TT / (2 * np.pi) + t * ZZ) + a * np.sin(2 * np.pi * f * ZZ + 2 * TT + u(0, 6)) \
            + 0.4 * a * np.sin(2 * np.pi * 2.3 * f * ZZ - 3 * TT + u(0, 6))
        saw = (phi % 1) ** u(0.5, 0.9)
        return u(0.03, 0.06) * (saw - 0.5) * (0.4 + 0.6 * fade)
    if kind == "crosshatch":   # raised criss-cross lines (embossed diamond lattice, not holes)
        n = int(rng.integers(6, 16)); t = u(0.5, 1.4); w = u(0.04, 0.08)
        d = np.minimum(_frac_dist(n * (TT / (2 * np.pi) + t * ZZ)), _frac_dist(n * (TT / (2 * np.pi) - t * ZZ)))
        return u(0.015, 0.03) * np.exp(-(d / w) ** 2) * fade
    if kind == "honeycomb_relief":   # regular hexagonal dimples
        n = int(rng.integers(10, 24)); cw = 2 * np.pi * np.median(r) / n; rows = 1 / (cw * u(0.85, 1.1))
        b = rows * ZZ; a = n * TT / (2 * np.pi) + 0.5 * (np.floor(b) % 2)
        x = (a - np.floor(a) - 0.5) * 2; y = (b - np.floor(b) - 0.5) * 2
        d = np.maximum(np.abs(x) * 0.866 + np.abs(y) * 0.5, np.abs(y))
        return u(0.02, 0.04) * (np.clip(d, 0, 1) ** 2 - 0.5) * fade
    if kind == "melon":        # soft full-height lobes (pumpkin / melon ribs), fading up a narrow neck
        n = int(rng.integers(5, 14))
        rel = (r / r.max())[:, None]
        return u(0.04, 0.08) * (np.abs(np.cos(n * TT / 2)) ** 0.6 - 0.6) * np.clip((rel - 0.35) / 0.3, 0, 1) * fade
    if kind == "swept_lines":  # thin raised lines or grooves sweeping round the body, straight or curving
        n = int(rng.integers(6, 30)); t = u(0.2, 1.0) * pick(rng, [-1, 1]); a = u(0, 0.25) * pick(rng, [0, 1])
        phi = n * (TT / (2 * np.pi) + t * ZZ + a * np.sin(2 * np.pi * u(0.5, 1.5) * ZZ + u(0, 6)))
        w = u(0.06, 0.16); sgn = pick(rng, [1, 1, -1])
        win = 1.0
        if rng.random() < 0.3:   # only on one side, in a sweeping band
            th0 = u(0, 2 * np.pi); ph = np.angle(np.exp(1j * (TT - th0 - 2 * np.pi * t * ZZ)))
            win = np.exp(-(ph / u(1.0, 1.8)) ** 2)
        _STASH["swept_sign"] = sgn
        return sgn * u(0.012, 0.03) * np.exp(-(_frac_dist(phi) / w) ** 2) * fade * win
    if kind == "emboss":       # raised (or recessed) repeating shapes: stars, triangles, hexagons ... in a band
        mm, words = motif_mask(rng, r)
        zb = u(0.08, 0.3); zt = u(0.6, 0.92); sgn = pick(rng, [1, 1, -1])
        band = np.clip(np.minimum(ZZ - zb, zt - ZZ) / (2 * PX), 0, 1)
        shape = [k for k, v in MOTIF_WORDS.items() if v is words][0]
        _STASH["emboss"] = (shape, sgn)
        return sgn * u(0.015, 0.03) * (1 - mm) * band
    if kind == "banded":
        k = int(rng.integers(4, 14))
        return u(0.02, 0.04) * np.cos(2 * np.pi * k * ZZ) * fade
    raise ValueError(kind)


SURFACES = {
    "smooth": ["smooth", "plain", "minimal"],
    "ribbed": ["ribbed", "fluted", "vertically ridged", "with vertical ribs"],
    "spiral": ["spiral", "twisted", "swirled", "spiral ribbed", "twisted fluted"],
    "soft_spiral": ["soft spiral", "gently twisted", "soft swirl", "softly spiralled"],
    "faceted": ["faceted", "geometric", "angular", "polygonal"],
    "twisted_faceted": ["twisted faceted", "twisted geometric", "spiralling faceted"],
    "rough": ["natural rock", "rough organic", "rocky", "raw stone", "irregular organic", "natural"],
    "hammered": ["hammered", "dimpled", "textured"],
    "carved": ["carved", "chiselled", "hand-carved scalloped", "faceted rock", "sculpted rock", "carved stone"],
    "folds": ["folded petal", "folded fabric", "draped folds", "flowing petal folds", "ruffled", "calla lily folds"],
    "lowpoly": ["low-poly", "low poly faceted", "geometric low-poly", "triangular faceted", "polygonal low-poly"],
    "star": ["star-shaped", "spiky star", "twisted star", "star cross-section"],
    "fins": ["swept fins", "layered sweeping fins", "sculpted sweeping ridges", "wave fins", "flowing fins"],
    "throwing": ["wheel-thrown", "with throwing lines", "with fine horizontal ridges", "ringed wheel-thrown"],
    "wavy": ["wavy", "undulating", "rippled"],
    "banded": ["ringed", "banded", "horizontally ridged"],
    "lotus_panels": ["carved lotus petal", "with carved lotus petal panels", "lotus-panelled", "with a band of lotus petals"],
    "gadroon": ["gadrooned", "with gadrooned lobes", "lobed", "with fluted lobes"],
    "origami": ["origami", "origami pleated", "folded paper pleats", "accordion pleated", "geometric pleated",
                "diamond pleated origami", "paper-fold"],
    "layered": ["layered wave", "flowing layered lines", "layered leaf texture", "sculpted flowing lines",
                "layered petal", "overlapping wave texture", "flowing line relief"],
    "crosshatch": ["criss-cross relief", "raised diamond lattice relief", "embossed criss-cross", "quilted diamond",
                   "raised crossing lines", "diamond quilted"],
    "honeycomb_relief": ["honeycomb textured", "dimpled honeycomb", "hexagonal dimpled", "honeycomb relief",
                         "textured honeycomb"],
    "melon": ["melon-lobed", "pumpkin-ribbed", "softly lobed", "soft lobed", "fluted melon"],
    "swept_lines": ["swept line", "sweeping line", "swept groove", "diagonal swept line", "curved swept line"],
    "emboss": ["embossed", "raised pattern", "relief-patterned", "embossed geometric"],
}
EMBOSS_NAMES = {"triangle": "triangles", "rect": "rectangles", "brick": "bricks", "hex": "hexagons", "circle": "circles",
                "diamond": "diamonds", "wave": "waves", "scale": "fish scales", "star": "stars", "cross": "crosses",
                "chevron": "chevrons", "quatrefoil": "quatrefoils", "arch": "arches"}
# textures that can be laid on top of another surface (weights)
OVERLAY_W = {"swept_lines": 3.0, "emboss": 2.5, "crosshatch": 1.0, "throwing": 1.0, "hammered": 0.8, "banded": 0.6,
             "layered": 1.0, "fins": 1.0, "honeycomb_relief": 0.6}
P_OVERLAY = 0.18


def surface_words(rng, kind):
    """Caption words for a surface, with the actual shape names for embossed patterns and line direction."""
    if kind == "emboss":
        shape, sgn = _STASH["emboss"]; nm = EMBOSS_NAMES[shape]; shape = {"rect": "rectangle", "scale": "fish-scale"}.get(shape, shape)
        return pick(rng, [f"with raised {nm}", f"embossed {shape} pattern", f"with a raised {shape} relief", f"{shape}-embossed"]
                    if sgn > 0 else [f"with recessed {nm}", f"debossed {shape} pattern", f"with carved-in {nm}", f"impressed {shape} pattern"])
    if kind == "swept_lines":
        return pick(rng, ["with swept raised lines", "with sweeping raised lines", "with curved swept lines", "swept line"]
                    if _STASH["swept_sign"] > 0 else ["with swept grooves", "with sweeping incised lines", "with diagonal swept grooves", "swept groove"])
    return pick(rng, SURFACES[kind])
SURF_W = {"smooth": 3, "ribbed": 1.2, "spiral": 1, "soft_spiral": 1, "faceted": 1, "twisted_faceted": 0.6,
          "rough": 1.0, "hammered": 0.6, "wavy": 0.5, "banded": 0.5, "carved": 1.0, "throwing": 1.0, "fins": 1.5,
          "star": 0.5, "folds": 0.8, "lowpoly": 0.9, "lotus_panels": 0.4, "gadroon": 0.4,
          "origami": 0.8, "layered": 0.8, "crosshatch": 0.6, "honeycomb_relief": 0.6, "melon": 0.6,
          "swept_lines": 0.8, "emboss": 0.7}

# ---------------------------------------------------------------- openwork mask (holes through the wall)
PX = 1.0 / Z  # one map pixel in height units (feature sizes stay in these units on a hi-res grid)
T_FEAT = T    # map columns that minimum strut widths are measured in


def _frac_dist(x):
    return np.abs(x - np.round(x))  # distance to nearest integer


MOTIFS = ["triangle", "rect", "brick", "hex", "circle", "diamond", "wave", "scale", "star", "cross", "chevron",
          "quatrefoil", "arch"]
MOTIF_WORDS = {
    "triangle": ["triangle lattice", "with triangular cut-outs", "geometric triangle openwork", "repeating triangle holes"],
    "rect": ["rectangular cut-outs", "with rectangular windows", "rectangle grid openwork", "with tall rectangular slots"],
    "brick": ["brick pattern openwork", "staggered rectangle cut-outs", "brick lattice"],
    "hex": ["hexagonal honeycomb", "with hexagon cut-outs", "honeycomb lattice", "hex grid openwork"],
    "circle": ["with circle cut-outs", "pierced with rows of circles", "round hole pattern", "dotted circle openwork"],
    "diamond": ["with diamond holes", "diamond lattice", "argyle diamond cut-outs", "harlequin diamond openwork"],
    "wave": ["wavy curved slots", "with curving wave cut-outs", "flowing curved openwork", "undulating slot pattern"],
    "scale": ["fish-scale openwork", "scalloped scale cut-outs", "with crescent cut-outs", "dragon scale lattice"],
    "star": ["with star cut-outs", "star-pierced", "repeating star holes", "starry openwork"],
    "cross": ["with cross cut-outs", "plus-shaped holes", "cross pattern openwork"],
    "chevron": ["chevron openwork", "with zigzag chevron slots", "herringbone cut-outs"],
    "quatrefoil": ["quatrefoil pierced", "with quatrefoil cut-outs", "gothic quatrefoil openwork", "four-leaf clover cut-outs"],
    "arch": ["with arched window cut-outs", "gothic arch openwork", "arcade of arched windows"],
}


def motif_mask(rng, r, shape=None, n=None):
    """Symmetric repeating hole motif on a (theta, z) cell grid: n cells around, rows up. Cells are about square
    in arc length, hole SDF in cell-local height units, ligaments >= 3 px. Returns (mask, words)."""
    u = rng.uniform
    shape = shape or pick(rng, MOTIFS)
    nmax = max(4, int(2 * np.pi * np.median(r) / (9 * PX)))
    if n is None:
        n = int(rng.integers(min(5, nmax - 1), min(18, nmax) + 1))
    cw = 2 * np.pi * np.median(r) / n
    asp = u(0.7, 1.5) if shape not in ("rect", "brick", "arch") else u(1.2, 2.2)    # cell height / width
    rows = float(np.clip(1 / (cw * asp), 2.5, 1 / (9 * PX)))
    a = n * TT / (2 * np.pi); b = rows * ZZ
    stagger = shape in ("hex", "circle", "brick", "scale", "star", "quatrefoil")
    if stagger:
        a = a + 0.5 * (np.floor(b) % 2)
    W = 2 * np.pi * r[:, None] / n + 0 * TT; H = 1 / rows
    x = (a - np.floor(a) - 0.5) * W; y = (b - np.floor(b) - 0.5) * H
    lw = np.maximum(3 * PX, u(0.12, 0.28) * np.minimum(W, H))
    hx = np.maximum((W - lw) / 2, 1e-4); hy = max((H - lw.min()) / 2, 1e-4)
    hm = np.minimum(hx, hy)
    if shape in ("rect", "brick"):
        d = np.maximum(np.abs(x) - hx, np.abs(y) - hy)
    elif shape == "triangle":   # alternating up / down triangles
        s = np.where((np.floor(a) + np.floor(b)) % 2 == 0, 1.0, -1.0); ys = y * s
        d1 = -ys - hy
        d2 = (np.abs(x) * 2 * hy + (ys + hy) * hx - 2 * hx * hy) / np.sqrt((2 * hy) ** 2 + hx ** 2)
        d = np.maximum(d1, d2)
    elif shape == "hex":
        d = np.maximum(np.abs(x) * 0.866 + np.abs(y) * 0.5, np.abs(y)) - hm
    elif shape == "circle":
        d = np.sqrt(x ** 2 + y ** 2) - hm
    elif shape == "diamond":
        d = (np.abs(x) / hx + np.abs(y) / hy - 1) * hm / np.sqrt(2)
    elif shape == "wave":       # S-curved slots
        yc = 0.65 * hy * np.sin(2 * np.pi * (x / W) * 1.0)
        d = np.maximum(np.abs(y - yc) - 0.3 * hy, np.abs(x) - hx)
    elif shape == "scale":      # crescent: disc minus a shifted disc
        c1 = np.sqrt(x ** 2 + (y + 0.15 * H) ** 2) - hm
        c2 = np.sqrt(x ** 2 + (y + 0.15 * H - 0.55 * hm) ** 2) - hm * 0.85
        d = np.maximum(c1, -c2)
    elif shape == "star":
        k = int(pick(rng, [5, 6, 8])); phi = np.arctan2(y, x) - np.pi / 2
        rr = hm * (0.5 + 0.5 * np.abs(np.cos(k * phi / 2)) ** 3)
        d = (np.sqrt(x ** 2 + y ** 2) - rr) * 0.7
    elif shape == "cross":
        t = 0.32
        d = np.minimum(np.maximum(np.abs(x) - hx, np.abs(y) - t * hy), np.maximum(np.abs(x) - t * hx, np.abs(y) - hy))
    elif shape == "chevron":
        k = hy / np.maximum(hx, 1e-4) * 0.8
        d = np.maximum(np.abs(y - k * np.abs(x) + 0.3 * hy) - 0.28 * hy, np.abs(x) - hx)
    elif shape == "quatrefoil":
        q = 0.52 * hm
        d = np.min([np.sqrt((x - ox) ** 2 + (y - oy) ** 2) - 0.46 * hm for ox, oy in ((q, 0), (-q, 0), (0, q), (0, -q))], 0)
    elif shape == "arch":       # rectangle with a round top
        rt = hx
        body = np.maximum(np.abs(x) - hx, np.maximum(-y - hy, y - (hy - rt)))
        top = np.sqrt(x ** 2 + np.maximum(y - (hy - rt), 0) ** 2) - rt
        d = np.minimum(body, np.where(y > hy - rt, top, 9))
    else:
        raise ValueError(shape)
    d = np.where(W > 8 * PX, d, 1.0)          # no holes where the vase is too narrow for ligaments
    m = np.clip(0.5 + d / PX, 0, 1)
    return m, MOTIF_WORDS[shape]


def _sym_seeds(rng, n_total, r, zlo=0.0, zhi=1.0, margin=0.0):
    """Seed points (theta, z) with k-fold rotational symmetry (and a mirror half the time). Returns arrays and k."""
    k = int(rng.integers(3, 9)); mirror = rng.random() < 0.5
    sec = 2 * np.pi / k
    ns = max(2, n_total // (k * (2 if mirror else 1)))
    th = rng.uniform(margin, sec / (2 if mirror else 1) - margin, ns) if sec / (2 if mirror else 1) > 2 * margin else np.full(ns, sec / 4)
    zz = rng.uniform(zlo, zhi, ns)
    if mirror:
        th = np.concatenate([th, sec - th]); zz = np.concatenate([zz, zz])
    TH_ = np.concatenate([th + j * sec for j in range(k)]); ZZ_ = np.tile(zz, k)
    return TH_, ZZ_, k


def openwork(rng, kind, r, zb=None, zt=None, partial=None, n=None, pshape=None):
    """Returns mask in [0,1] (1 = wall) for the open region, caption words, partial flag and radial relief.
    Solid foot and neck bands keep it one piece."""
    u = rng.uniform
    relief = 0.0
    zb_, zt_ = u(0.06, 0.16), u(0.5, 0.9)
    zb = zb_ if zb is None else zb; zt = zt_ if zt is None else zt
    n_force = n
    if kind in ("lattice", "slots", "slats"):
        n = int(rng.integers(6, 21 if kind == "lattice" else 17)); n = n_force or n
        t = 0.0 if kind == "slats" else u(0.3, 1.2) * pick(rng, [-1, 1])
        sp = T / n  # spacing in pixels
        hw = u(0.12, 0.25) if kind == "lattice" else u(0.3, 0.45)
        hw = max(hw, 1.3 * n / T_FEAT)   # struts at least ~2.6 px wide (about 4 mm on a 200 mm vase)
        d1 = _frac_dist(n * (TT / (2 * np.pi) + t * ZZ))
        if kind == "lattice":
            d2 = _frac_dist(n * (TT / (2 * np.pi) - t * ZZ))
            m = np.clip(0.5 + (hw - np.minimum(d1, d2)) * sp, 0, 1)
        else:
            m = np.clip(0.5 + (hw - d1) * sp, 0, 1)
        if kind == "lattice" and n >= 15:
            words_extra = ["fine diamond lattice", "dense lattice", "intricate lattice", "fine mesh"]
        elif kind == "lattice" and n <= 9:
            words_extra = ["large-cell lattice", "bold lattice", "chunky lattice"]
        else:
            words_extra = []
        words = {"lattice": words_extra + ["open lattice", "criss-cross spiral lattice", "openwork lattice", "hollow lattice",
                             "lattice with empty spaces", "cut-out lattice"],
                 "slots": ["spiral slotted", "open spiral", "spiral cut-out", "with open spiral gaps"],
                 "slats": ["vertical slatted", "open slatted", "with vertical slots"]}[kind]
    elif kind == "organic":   # curved crossing struts of varying width, raised from the surface
        n = int(rng.integers(5, 12)); t = u(0.2, 0.7); b = u(0.08, 0.25) / n * pick(rng, [-1, 1]); n = n_force or n
        k = u(0.6, 1.6); phi = u(0, 2 * np.pi)
        g = t * ZZ + b * n * np.sin(np.pi * k * ZZ + phi) / n
        sp = T / n
        hw = np.maximum(u(0.08, 0.15) * (1 + 0.5 * np.sin(2 * np.pi * u(0.5, 1.5) * ZZ + u(0, 6))), 1.3 * n / T_FEAT)
        d1 = _frac_dist(n * (TT / (2 * np.pi) + g)); d2 = _frac_dist(n * (TT / (2 * np.pi) - g))
        dmin = np.minimum(d1, d2)
        m = np.clip(0.5 + (hw - dmin) * sp, 0, 1)
        words = ["organic lattice", "flowing curved lattice", "organic openwork", "sculptural curved struts",
                 "parametric lattice", "with curving open struts"]
        relief = u(0.03, 0.07) * np.clip(1 - dmin / np.maximum(hw, 1e-3), 0, 1) ** 0.5
    elif kind == "grid":       # square holes: horizontal + vertical struts
        n = int(rng.integers(8, 24)); rows = int(n * u(0.6, 1.4)); n = n_force or n; sp = T / n
        hw = max(u(0.12, 0.25), 1.3 * n / T_FEAT)
        dv = _frac_dist(n * TT / (2 * np.pi)); dh = _frac_dist(rows * ZZ)
        m = np.clip(0.5 + (hw - np.minimum(dv, dh * (Z / rows) / sp)) * sp, 0, 1)
        words = ["square grid lattice", "grid openwork", "waffle grid", "with square cut-outs", "geometric grid lattice"]
    elif kind == "bubbles":    # round holes of varied size, thick webs; k-fold symmetric (and mirrored) most of the time
        rmax_h = u(0.04, 0.09); holes = []
        rz = lambda z: max(float(np.interp(z, ZS, r)), 0.12)
        if rng.random() < 0.85:
            k = int(rng.integers(3, 9)); mirror = rng.random() < 0.5; sec = 2 * np.pi / k; span = sec / (2 if mirror else 1)
            base = []
            for _ in range(300):
                zc = u(0.15, 0.85); rad = rmax_h * u(0.4, 1.0); rc = rz(zc)
                marg = (rad + 1.5 * PX) / rc          # angular margin keeps the copies apart
                if span < 2 * marg: continue
                thc = u(marg, span - marg)
                c = np.array([rc * np.cos(thc), rc * np.sin(thc), zc])
                if all(np.linalg.norm(c - h[0]) > rad + h[1] + 2.5 * PX for h in base):
                    base.append((c, rad, thc, zc, rc))
                if len(base) >= max(2, 60 // k): break
            for c, rad, thc, zc, rc in base:
                for t_ in [thc + j * sec for j in range(k)] + ([sec - thc + j * sec for j in range(k)] if mirror else []):
                    holes.append((np.array([rc * np.cos(t_), rc * np.sin(t_), zc]), rad))
            sym = True
        else:
            q0 = cyl_points(np.maximum(r, 0.12)).reshape(-1, 3)
            for _ in range(400):
                c = q0[rng.integers(len(q0))]; rad = rmax_h * u(0.4, 1.0)
                if c[2] < 0.15 or c[2] > 0.85: continue
                if all(np.linalg.norm(c - h[0]) > rad + h[1] + 2.5 * PX for h in holes):
                    holes.append((c, rad))
                if len(holes) > 60: break
            sym = False
        q = cyl_points(np.maximum(r, 0.12)).reshape(-1, 3)
        dist = np.full(len(q), 9.0)
        for c, rad in holes:
            dist = np.minimum(dist, np.linalg.norm(q - c, axis=1) - rad)
        m = np.clip(0.5 + dist.reshape(TT.shape) / PX, 0, 1)
        words = ["with round holes", "bubble cut-out", "with organic round openings", "pierced with circles", "holey"]
        if sym:
            words = words[:3] + ["with symmetric round holes", "with a symmetric bubble pattern"]
    elif kind == "voronoi":
        p = cyl_points(np.maximum(r, 0.12)).reshape(-1, 3)
        n = int(rng.integers(30, 110))
        sym = rng.random() < 0.85
        if sym:   # k-fold (often mirrored) seed layout: symmetric cells
            ths, zs_, _k = _sym_seeds(rng, n, r)
            rs_ = np.maximum(np.interp(zs_, ZS, r), 0.12)
            seeds = np.stack([rs_ * np.cos(ths), rs_ * np.sin(ths), zs_], 1)
        else:
            seeds = p[rng.choice(len(p), n, replace=False)]
        d = np.sqrt(((p[:, None] - seeds[None]) ** 2).sum(-1)); d.sort(1)
        w = u(0.024, 0.04)
        m = np.clip(0.5 + (w - (d[:, 1] - d[:, 0])) / PX, 0, 1).reshape(TT.shape)
        words = ["voronoi openwork", "organic openwork", "web-like cut-out", "with organic holes", "open voronoi"]
        if sym:
            words = words[:3] + ["symmetric voronoi openwork", "kaleidoscope voronoi cut-out"]
    elif kind == "perforated":
        nmax = max(4, int(2 * np.pi * np.median(r) / (10 * PX)))   # keep holes >= ~10 px apart around narrow vases
        n = int(rng.integers(min(8, nmax - 1), min(20, nmax) + 1))
        arc_med = 2 * np.pi * np.median(r) / n
        rows = float(np.clip(1 / (arc_med * u(0.8, 1.3)), 3, 1 / (10 * PX)))   # roughly square cells, >= 10 px tall
        a = n * TT / (2 * np.pi); b = rows * ZZ
        a = a + 0.5 * (np.round(b) % 2)  # hex offset, switched between rows (holes sit on integer b)
        arc = 2 * np.pi * r[:, None] / n           # column spacing as arc length (height units)
        dx = _frac_dist(a) * arc; dz = _frac_dist(b) / rows
        rad = np.minimum(u(0.25, 0.42) * np.minimum(arc, 1 / rows), (np.minimum(arc, 1 / rows) - 3 * PX) / 2)
        rad = np.where(arc > 8 * PX, rad, 0)  # no holes where the vase is too narrow to keep ligaments
        shape = pick(rng, ["round", "diamond", "hex", "leaf", "leaf"]); shape = pshape or shape
        if shape == "round":
            dd = np.sqrt(dx ** 2 + dz ** 2)
        elif shape == "diamond":
            dd = (np.abs(dx) + np.abs(dz)) / np.sqrt(2)
        elif shape == "hex":
            dd = np.maximum(np.abs(dx) * 0.866 + np.abs(dz) * 0.5, np.abs(dz))
        if shape == "leaf":   # pointed oval (vesica), tall: width tapers to points at top and bottom
            hgt = 0.42 / rows; wid = np.minimum(0.42 * arc, (arc - 3 * PX) / 2)
            wid = np.where(arc > 8 * PX, wid, 0)
            dd = np.abs(dx) - wid * np.clip(1 - (dz / hgt) ** 2, 0, 1) ** 0.8
            m = np.clip(0.5 + dd / PX, 0, 1)
        else:
            m = np.clip(0.5 + (dd - rad) / PX, 0, 1)
        words = {"round": ["perforated", "with round holes", "pierced", "with circular cut-outs"],
                 "diamond": ["with diamond holes", "diamond perforated", "diamond cut-out"],
                 "hex": ["honeycomb", "hexagonal perforated", "with hexagon holes", "honeycomb lattice"],
                 "leaf": ["with leaf-shaped cut-outs", "moorish cut-out", "with pointed oval cut-outs", "ogee pierced"]}[shape]
    elif kind == "motif":      # repeating symmetric hole shapes: triangles, rectangles, hexagons, waves, stars ...
        m, words = motif_mask(rng, r, shape=pshape, n=n_force)
    else:
        raise ValueError(kind)
    band = (ZZ > zb) & (ZZ < zt)
    soft_band = np.clip(np.minimum(ZZ - zb, zt - ZZ) / (2 * PX), 0, 1)
    m = 1 - (1 - m) * soft_band * band
    partial_ = rng.random() < 0.35
    partial = partial_ if partial is None else partial
    if partial:  # open only on one side, along a sweeping helical window (like the reference print)
        th0 = u(0, 2 * np.pi); t = u(0.2, 0.6) * pick(rng, [-1, 1]); width = u(1.2, 2.2)
        ph = np.angle(np.exp(1j * (TT - th0 - 2 * np.pi * t * ZZ)))
        win = np.clip(0.5 + (width - np.abs(ph)) / (2 * np.pi / T * 1.5), 0, 1)
        m = 1 - (1 - m) * win
        words = words + [w + " with a solid swoosh" for w in words[:2]] + ["partly open " + words[0]]
    return m, words, partial, relief * (1 - m * 0) * (ZZ > zb) * (ZZ < zt)


def petal_rim(rng):
    """Mask that cuts the top edge into petals / scallops (1 = wall)."""
    u = rng.uniform
    n = int(rng.integers(3, 10)); depth = u(0.08, 0.25); p = u(0.4, 2.0)
    kind = pick(rng, ["petal", "scallop", "wave", "slant"])
    c = np.abs(np.cos(n * TT / 2))
    th0 = u(0, 2 * np.pi)
    prof = {"petal": c ** p, "scallop": 1 - (1 - c) ** 0.5, "wave": 0.5 + 0.5 * np.cos(n * TT),
            "slant": 0.5 + 0.5 * np.cos(TT - th0)}[kind]
    if kind == "slant": depth = u(0.05, 0.15)
    top = 1 - depth * (1 - prof)
    m = np.clip(0.5 + (top - ZZ) / PX, 0, 1)
    words = {"petal": ["petal rim", "pointed petal rim", "petal-topped", "with a petal rim"],
             "scallop": ["scalloped rim", "scalloped edge", "with a scalloped rim"],
             "wave": ["wavy rim", "undulating rim", "with a wavy rim"],
             "slant": ["slanted opening", "angled rim", "with a tilted opening", "asymmetric slanted top"]}[kind]
    return m, words


def connected(mask):
    """True if the wall (mask > 0.5) is one piece, counting the theta seam as connected."""
    from scipy.ndimage import label
    lab, n = label(mask > 0.5)
    if n <= 1:
        return True
    parent = list(range(n + 1))
    def f(a):
        while parent[a] != a: a = parent[a]
        return a
    for a, b in zip(lab[:, 0], lab[:, -1]):
        if a and b: parent[f(a)] = f(b)
    return len({f(i) for i in range(1, n + 1)}) == 1


def _wall_parts(mask):
    """Seam-aware labels of the wall: (label image, sorted list of (size, root))."""
    from scipy.ndimage import label
    lab, n = label(mask > 0.5)
    parent = list(range(n + 1))
    def f(a):
        while parent[a] != a: a = parent[a]
        return a
    for a, b in zip(lab[:, 0], lab[:, -1]):
        if a and b: parent[f(a)] = f(b)
    root = np.array([f(i) for i in range(n + 1)]); lab = root[lab]
    sizes = sorted(((int((lab == r).sum()), r) for r in set(root[1:].tolist())), reverse=True)
    return lab, sizes


def repair_mask(mask):
    """Make a generated wall mask one piece, as the training data always is.
    A sampled mask can cut a full ring of holes, leaving a loose band. Add thin vertical struts
    (between each column's lowest and highest wall pixel, so rim cuts stay open), more of them
    if needed; as a last resort drop the pieces still loose."""
    mask = mask.copy()
    if mask.min() >= 0.5 or connected(mask):
        return mask
    nz, nt = mask.shape
    for k in (4, 6, 8, 12, 16):
        for c in (np.arange(k) * nt // k):
            cols = [c % nt, (c + 1) % nt]
            w = (mask[:, cols] > 0.5).any(1).nonzero()[0]
            if len(w):
                mask[w[0]:w[-1] + 1, cols] = 1.0
        if connected(mask):
            return mask
    lab, sizes = _wall_parts(mask)
    mask[(lab != sizes[0][1]) & (mask > 0.5)] = 0.0
    return mask


OPEN_KINDS = ["lattice", "slots", "slats", "voronoi", "perforated", "organic", "grid", "bubbles", "motif"]
OPEN_W = [1.8, 0.8, 0.5, 0.8, 1.0, 1.5, 0.7, 0.8, 3.0]
P_RIM = 0.15
P_OPEN = 0.42

# ---------------------------------------------------------------- materials / colour
PALETTE = {
    "white": (0.92, 0.91, 0.88), "cream": (0.93, 0.88, 0.76), "black": (0.07, 0.07, 0.08),
    "charcoal": (0.22, 0.22, 0.23), "grey": (0.55, 0.55, 0.55), "sage green": (0.62, 0.68, 0.55),
    "emerald green": (0.05, 0.42, 0.25), "teal": (0.1, 0.45, 0.48), "blue": (0.2, 0.38, 0.7),
    "cobalt blue": (0.05, 0.18, 0.6), "navy": (0.07, 0.1, 0.28), "pink": (0.9, 0.6, 0.65),
    "blush": (0.9, 0.75, 0.72), "mustard yellow": (0.85, 0.65, 0.15), "rust": (0.65, 0.28, 0.12),
    "brown": (0.4, 0.26, 0.15), "sand": (0.82, 0.73, 0.58), "terracotta": (0.76, 0.4, 0.24),
    "red": (0.7, 0.1, 0.1), "lilac": (0.7, 0.6, 0.8), "gold": (0.83, 0.66, 0.25),
    "celadon": (0.66, 0.76, 0.72), "pale blue": (0.68, 0.78, 0.86), "ochre": (0.8, 0.58, 0.22),
    "ivory": (0.95, 0.93, 0.85), "oatmeal": (0.84, 0.78, 0.68), "copper": (0.66, 0.36, 0.2),
    "bronze": (0.45, 0.33, 0.2), "orange": (0.88, 0.45, 0.12),
}


def col(name):
    return np.array(PALETTE[name])


def material(rng, kind, R):
    if kind in HIST_MATS:
        return hist_material(rng, kind, R)
    u = rng.uniform
    p = cyl_points(R)
    shade = lambda: fbm(rng, p, f0=1, f1=6)[..., None]
    if kind == "marble":
        base = pick(rng, ["white", "white", "cream", "grey", "black", "emerald green", "pink"])
        vein = {"white": "charcoal", "cream": "brown", "grey": "white", "black": "white",
                "emerald green": "white", "pink": "white"}[base]
        d = rng.normal(size=3); d /= np.linalg.norm(d)
        warp = fbm(rng, p, f0=2, f1=10, beta=0.9) * u(1.5, 3.0)
        v = np.abs(np.sin(u(6, 14) * (p @ d) + warp))
        veins = (1 - v) ** u(8, 20)
        c = col(base) * (1 + 0.05 * shade()) * (1 - veins[..., None]) + col(vein) * veins[..., None]
        return c, [f"{base} marble", "marble", f"{base} and {vein} marble"], base
    if kind == "stone":
        base = pick(rng, ["grey", "sand", "brown", "charcoal", "cream"])
        mott = fbm(rng, p, f0=2, f1=20, beta=0.7)[..., None]
        spk = (fbm(rng, p, f0=150, f1=260, beta=0.0) > 1.9)[..., None]
        c = col(base) * (1 + 0.12 * mott) * (1 - 0.5 * spk)
        return c, [f"{base} stone", "natural stone", "stone", "travertine" if base == "sand" else f"{base} granite"], base
    if kind == "glazed":
        base = pick(rng, list(PALETTE))
        c = col(base) * (1 + 0.04 * shade()) * (0.92 + 0.08 * ZZ[..., None])
        return c, [f"{base} glazed ceramic", f"glossy {base} glazed", f"{base} glaze", f"{base} ceramic"], base
    if kind == "reactive":
        a, b = rng.choice([k for k in PALETTE if k != "gold"], 2, replace=False)
        line = u(0.45, 0.8) + 0.06 * fbm(rng, p, f0=3, f1=12)
        m = np.clip((ZZ - line) / 0.03 + 0.5, 0, 1)[..., None]
        c = col(b) * (1 - m) + col(a) * m
        c *= 1 + 0.06 * fbm(rng, p, f0=4, f1=20)[..., None]
        return c, [f"{a} and {b} reactive glaze", f"{a} over {b} drip glaze", "drip glaze ceramic"], a
    if kind == "terracotta":
        c = col("terracotta") * (1 + 0.08 * shade())
        return c, ["terracotta", "unglazed terracotta", "clay", "rustic terracotta"], "terracotta"
    if kind == "speckled":
        base = pick(rng, ["cream", "white", "sand", "sage green", "grey"])
        spk = (fbm(rng, p, f0=150, f1=260, beta=0.0) > 1.7)[..., None]
        c = col(base) * (1 + 0.03 * shade()) * (1 - 0.6 * spk)
        return c, [f"speckled {base} stoneware", f"{base} speckled ceramic", "speckled stoneware"], base
    if kind == "matte":
        base = pick(rng, list(PALETTE))
        c = col(base) * (1 + 0.03 * shade())
        return c, [f"matte {base}", f"{base} matte ceramic", f"{base}", f"3D printed {base}", f"matte {base} 3D printed"], base
    if kind == "ombre":
        a, b = rng.choice(list(PALETTE), 2, replace=False)
        t = (ZZ ** u(0.7, 1.4))[..., None]
        c = col(a) * (1 - t) + col(b) * t
        return c, [f"{a} to {b} ombre", f"{a} and {b} gradient", "ombre"], a
    if kind == "dipped":
        g = pick(rng, [k for k in PALETTE if k not in ("terracotta", "sand")])
        line = u(0.3, 0.6) + 0.03 * fbm(rng, p, f0=3, f1=10)
        m = np.clip((ZZ - line) / 0.01 + 0.5, 0, 1)[..., None]
        clay = col("sand") * (1 + 0.08 * fbm(rng, p, f0=20, f1=60)[..., None])
        c = clay * (1 - m) + col(g) * m
        return c, [f"two-tone {g} dipped", f"{g} glaze dipped over raw clay", "half-dipped two-tone"], g
    if kind == "split":       # two-tone colour block with a slanted, gently curved boundary
        a, b = rng.choice([k for k in PALETTE if k != "gold"], 2, replace=False)
        line = u(0.25, 0.6) + u(0.05, 0.25) * np.cos(TT - u(0, 2 * np.pi)) + 0.02 * fbm(rng, p, f0=2, f1=6)
        m = np.clip((ZZ - line) / 0.008 + 0.5, 0, 1)[..., None]
        c = col(b) * (1 - m) + col(a) * m
        return c, [f"{a} and {b} two-tone", f"two-tone {a} and {b}", f"{a} with a {b} base", "two-tone colour block"], a
    if kind == "paper":       # plain folded paper / matte white card
        base = pick(rng, ["white", "white", "cream", "pale blue", "blush", "sage green", "grey"])
        c = col(base) * (1 + 0.015 * shade())
        return c, [f"{base} paper", "folded paper", f"{base} origami paper", "white paper" if base == "white" else f"{base} card"], base
    if kind == "metallic":
        base = pick(rng, ["gold", "grey", "rust"])
        nm = {"gold": "brass", "grey": "silver", "rust": "copper"}[base]
        c = col(base) * (0.8 + 0.25 * (0.5 + 0.5 * np.cos(TT * 2))[..., None])
        return c, [f"{nm}", f"metallic {nm}", f"polished {nm}"], base
    if kind == "crackle":  # glaze with dark craquelure lines
        base = pick(rng, ["ivory", "celadon", "pale blue", "white", "copper", "ochre", "grey"])
        q = p.reshape(-1, 3); n = int(rng.integers(150, 400))
        seeds = q[rng.choice(len(q), n, replace=False)] + rng.normal(scale=0.01, size=(n, 3))
        d = np.sqrt(((q[:, None] - seeds[None]) ** 2).sum(-1)); d.sort(1)
        edge = np.exp(-((d[:, 1] - d[:, 0]) / 0.004) ** 2).reshape(TT.shape)[..., None]
        line = col("black") if base != "black" else col("white")
        c = col(base) * (1 + 0.06 * shade()) * (1 - edge) + line * edge
        nm = "raku" if base in ("copper", "grey") else f"{base} crackle"
        return c, [f"{base} crackle glaze", f"{nm}", f"crackled {base} glaze", "crazed glaze"], base
    if kind == "raku":  # metallic copper with smoky black patches
        sm = np.clip(0.5 + 0.8 * fbm(rng, p, f0=2, f1=12), 0, 1)[..., None]
        flash = (0.5 + 0.5 * fbm(rng, p, f0=4, f1=20))[..., None]
        tint = pick(rng, ["teal", "blue", "cobalt blue", "copper"])
        k = rng.uniform(0.15, 0.6) if tint != "copper" else 0.1
        c = (col("copper") * (0.7 + 0.6 * flash) * (1 - k * (1 - flash)[..., :1]) + col(tint) * k * (1 - flash)) * (1 - sm) + col("black") * sm
        caps = ["raku", "copper raku", "smoky copper raku"] if tint == "copper" else \
            [f"copper and {tint} iridescent raku", f"copper and {tint} raku", f"iridescent {tint} and copper raku"]
        return c, caps, "copper"
    if kind == "flame":  # streaky variegated glaze, vertical streaks
        a = pick(rng, ["red", "rust", "brown", "orange", "copper", "cobalt blue"])
        b = pick(rng, ["black", "brown", "ochre", "cream"])
        q = p * np.array([4.0, 4.0, 0.6])
        t = np.clip(0.5 + 0.7 * fbm(rng, q, f0=2, f1=25, beta=0.6), 0, 1)[..., None]
        c = col(a) * (1 - t) + col(b) * t
        return c, [f"{a} flambe glaze", f"streaky {a} and {b} glaze", f"{a} flame glaze", "variegated glaze"], a
    if kind == "mottled":
        a, b = rng.choice([k for k in PALETTE if k not in ("gold",)], 2, replace=False)
        t = np.clip(0.5 + 0.9 * fbm(rng, p, f0=3, f1=30, beta=0.8), 0, 1)[..., None]
        c = col(a) * (1 - t) + col(b) * t
        return c, [f"mottled {a} and {b}", f"{a} mottled glaze", f"{a} and {b} blotchy glaze"], a
    if kind == "blush":
        base = pick(rng, ["white", "ivory", "cream"]); b = pick(rng, ["pink", "rust", "brown", "blush", "grey"])
        t = np.clip(0.9 * fbm(rng, p, f0=2, f1=10), 0, 1)[..., None] * 0.7
        c = col(base) * (1 - t) + col(b) * t
        return c, [f"{base} with {b} blush", f"{base} and {b} flashing", "soft blush glaze"], base
    if kind == "stripes":  # horizontal agate / striated bands
        cs = [col(k) for k in rng.choice(["brown", "cream", "ochre", "sand", "charcoal", "white", "rust", "grey"], 3, replace=False)]
        k = u(6, 20)
        ph = 2 * np.pi * k * ZZ + 1.5 * fbm(rng, p, f0=1, f1=5)
        t1 = (0.5 + 0.5 * np.sin(ph))[..., None]; t2 = (0.5 + 0.5 * np.sin(2.3 * ph + 1))[..., None]
        c = cs[0] * t1 + cs[1] * (1 - t1); c = c * (1 - 0.4 * t2) + cs[2] * 0.4 * t2
        names = [k for k in PALETTE if any(np.allclose(col(k), cc) for cc in cs[:2])]
        a, b = (names + ["brown", "cream"])[:2]
        return c, [f"{a} and {b} horizontally striped", f"{a} and {b} striped", f"{a} and {b} banded", "horizontally striped"], a
    if kind == "dots":
        base = pick(rng, ["black", "navy", "white", "teal", "terracotta"]); dc = "white" if base in ("black", "navy", "teal", "terracotta") else "black"
        n = int(rng.integers(10, 26)); m = int(n * 1.2)
        g = np.cos(n * TT) * np.cos(2 * np.pi * m * ZZ / 2)
        dots = (g > u(0.6, 0.85))[..., None]
        c = col(base) * (1 - dots) + col(dc) * dots
        return c, [f"{base} with {dc} dots", f"{base} polka dot", f"dotted {base}"], base
    if kind == "ink":  # white with black ink splatter rising from the base
        base = pick(rng, ["white", "ivory", "cream"]); ink = pick(rng, ["black", "cobalt blue", "charcoal"])
        q = p * np.array([6, 6, 1.0])
        h = u(0.15, 0.4) + 0.15 * fbm(rng, q, f0=2, f1=30, beta=0.3)
        t = (ZZ < h)[..., None] * 1.0
        c = col(base) * (1 - t) + col(ink) * t
        return c, [f"{base} with {ink} ink splatter", f"{base} with {ink} brush drips at the base", "sumi ink splash"], base
    if kind == "lustre":  # dark metallic lustre with iridescent sheen
        base = pick(rng, ["black", "bronze", "charcoal", "brown"])
        sheen = (0.5 + 0.5 * np.cos(TT * 2 + 0.5 * fbm(rng, p, f0=1, f1=4)))[..., None]
        tint = col(pick(rng, ["copper", "gold", "pale blue", "lilac"]))
        c = col(base) * (1 - 0.5 * sheen) + tint * 0.5 * sheen
        return c, [f"{base} metallic lustre", f"iridescent {base}", f"{base} lustre glaze"], base
    raise ValueError(kind)


MATS = ["marble", "stone", "glazed", "reactive", "terracotta", "speckled", "matte", "ombre", "dipped", "metallic",
        "crackle", "raku", "flame", "mottled", "blush", "stripes", "dots", "ink", "lustre", "split", "paper"]
MAT_W = [1.2, 1.0, 1.5, 0.7, 0.6, 0.8, 1.2, 0.4, 0.5, 0.3,
         0.8, 0.5, 0.7, 0.7, 0.5, 0.6, 0.4, 0.4, 0.5, 0.5, 0.25]


# ---------------------------------------------------------------- outer shell layer (channels 8, 9)
# A second thin sheet at radius R + S where the shell mask Ms > 0.5. Where S < SHELL_T / 2 it merges with the
# body wall, which is how it attaches. Used for handles, petal / calla wraps round an inner vase, and lattice cages.
SHELL_T = 0.028      # sheet thickness (height units, ~5.6 mm on a 200 mm vase)
S_SCALE = 0.3        # channel 8 stores S / S_SCALE in [0, 1]
SHELL_WORDS = {
    "petals": ["with an outer petal shell", "wrapped in flaring petals", "with petals wrapping an inner vase",
               "double-walled petal wrap", "with a flower petal wrap", "lily petal wrap"],
    "calla_wrap": ["calla lily wrap", "with a wrapped calla lily petal", "wrapped in a single flaring petal",
                   "with a lily sheet wrapped around an inner vase"],
    "cage": ["with a lattice outer shell", "double-walled with an openwork cage", "with an outer openwork cage",
             "inner vase inside a lattice shell"],
}


def _soft(d):
    return np.clip(0.5 + d / PX, 0, 1)


def handles(rng, kind, count, r, R):
    """Handle strips in the shell layer. Returns S, Ms, caption words."""
    u = rng.uniform
    S = np.zeros((Z, T)); Ms = np.zeros((Z, T))
    zmax = ZS[int(np.argmax(r[: int(0.8 * Z)]))]
    up = ZS > zmax
    zn = ZS[up][int(np.argmin(r[up]))] if up.any() else 0.9
    th0 = u(0, 2 * np.pi)

    def vertical(thc, z1, z2, h, w):
        j = int(round(thc / (2 * np.pi) * T)) % T
        Rc = R[:, j]
        t = np.clip((ZS - z1) / max(z2 - z1, 1e-3), 0, 1)
        line = np.interp(z1, ZS, Rc) * (1 - t) + np.interp(z2, ZS, Rc) * t
        bulge = np.sin(np.pi * t) ** 0.7
        Rh = np.maximum(line + h * bulge, Rc + 1.6 * SHELL_T * np.sin(np.pi * t) ** 0.3)
        Rh = np.minimum(Rh, R_MAX)
        dth = np.angle(np.exp(1j * (TT - thc)))
        hw = w / (2 * np.maximum(Rh[:, None], 0.05))
        inz = (ZS >= z1 - 2.5 * PX) & (ZS <= z2 + 2.5 * PX)
        msk = _soft((hw - np.abs(dth)) * Rh[:, None]) * inz[:, None]
        sv = np.clip(Rh[:, None] - R, 0, None)
        return sv, msk

    def horizontal(thc, zc, h, arc, hz, lift):
        span = arc / max(np.interp(zc, ZS, r), 0.05)
        s = np.angle(np.exp(1j * (TT - thc))) / span + 0.5      # 0..1 across the loop
        pad = 2.5 * PX / (span * max(np.interp(zc, ZS, r), 0.05))  # ends run into the wall so they attach
        ins = (s >= -pad) & (s <= 1 + pad)
        sc = np.clip(s, 0, 1)
        zc_s = zc + lift * np.sin(np.pi * sc)
        Rz = np.array([np.interp(zc_s[0, j], ZS, R[:, j]) for j in range(T)])   # body radius under the loop
        Rh = np.minimum(Rz + h * np.sin(np.pi * sc[0]) ** 0.7 + 1e-4, R_MAX)
        msk = _soft(np.minimum(hz - np.abs(ZZ - zc_s), (0.5 + pad - np.abs(s - 0.5)) * Rh[None] * span)) * ins
        sv = np.clip(Rh[None] - R, 0, None)
        return sv, msk

    parts = []
    if kind in ("vertical", "tall", "lug", "hydria"):
        n_v = 1 if kind == "hydria" else count
        for j in range(n_v):
            thc = th0 + (np.pi if kind == "hydria" else 2 * np.pi * j / max(n_v, 1))
            if kind == "tall":
                z1, z2, h = u(0.45, 0.6), u(0.93, 0.97), u(0.09, 0.15)
            elif kind == "lug":
                zc = zmax + (zn - zmax) * u(0.3, 0.7); z1, z2, h = zc - u(0.03, 0.045), zc + u(0.03, 0.045), u(0.025, 0.04)
            else:
                z2 = float(np.clip(zn + u(0.0, 0.08), 0.6, 0.96))
                z1 = float(np.clip(zmax + (zn - zmax) * u(0.1, 0.55), 0.2, z2 - 0.1))
                h = u(0.05, 0.12)
            parts.append(vertical(thc, z1, z2, h, u(0.035, 0.06) if kind != "lug" else u(0.025, 0.035)))
    if kind in ("horizontal", "hydria"):
        n_h = 2
        zc = float(np.clip(zmax + u(-0.05, 0.12), 0.2, 0.9)) if kind == "hydria" else u(0.55, 0.88)
        h = u(0.05, 0.10); arc = u(0.12, 0.22); hz = u(0.015, 0.025); lift = u(0, 0.06)
        for j in range(n_h):
            thc = th0 + (np.pi / 2 + np.pi * j if kind == "hydria" else np.pi * j)
            parts.append(horizontal(thc, zc, h, arc, hz, lift))
    for sv, msk in parts:
        take = msk > Ms
        Ms = np.maximum(Ms, msk); S = np.where(take, sv, S)
    S = S * (Ms > 0.02)
    nh = len(parts)
    words = {1: ["with a handle", "with a single handle", "with one loop handle"],
             2: ["with two handles", "two-handled", "with a pair of handles"],
             3: ["with three handles"], 4: ["with four handles", "with four lug handles"]}.get(nh, ["with handles"])
    if kind == "horizontal": words = words + ["with two horizontal handles", "with loop handles on the sides"]
    if kind == "lug": words = ["with small lug handles", "with lug handles", "with small loop lugs on the shoulder"]
    if kind == "tall": words = words + ["with tall loop handles", "with high-swung handles"]
    return S, Ms, words


def shell_wrap(rng, kind, r, R):
    """Petal wrap, calla wrap or lattice cage. Returns S, Ms, words, inner-vase top (or None)."""
    u = rng.uniform
    zin = None
    if kind == "petals":
        n = int(rng.integers(2, 7)); cover = u(0.75, 1.0); za = u(0.0, 0.15); h = u(0.08, 0.22); p = u(1.4, 3.0)
        th0 = u(0, 2 * np.pi)
        s = np.angle(np.exp(1j * n * (TT - th0))) / (np.pi * cover)
        grow = np.clip((ZZ - za) / (1 - za), 0, 1) ** p
        curl = u(0.0, 0.08) * np.clip((ZZ - 0.75) / 0.25, 0, 1) ** 2                # tips flare outwards
        S = (h * grow + curl) * (0.8 + 0.2 * np.cos(np.pi * np.clip(s, -1, 1) / 2))
        ztop = 1 - u(0.15, 0.4) * np.abs(s) ** u(0.8, 2.0)
        Ms = _soft(np.minimum((1 - np.abs(s)) * np.pi * cover / n * np.maximum(R + S, 0.05), ztop - ZZ)) * (ZZ >= za - 0.03)
        zin = u(0.5, 0.85)
    elif kind == "calla_wrap":
        th0 = u(0, 2 * np.pi); span = u(1.2, 1.7) * np.pi; za = u(0.0, 0.12); h = u(0.10, 0.25); p = u(1.3, 2.6)
        sth = np.mod(TT - th0, 2 * np.pi) / span
        grow = np.clip((ZZ - za) / (1 - za), 0, 1) ** p
        S = h * grow * (0.35 + 0.65 * np.clip(sth, 0, 1)) + u(0.0, 0.06) * np.clip((ZZ - 0.75) / 0.25, 0, 1) ** 2
        ztop = 1 - u(0.2, 0.45) * np.abs(2 * np.clip(sth, 0, 1) - 1) ** u(1.0, 2.0)
        Ms = _soft(np.minimum((1 - sth) * span * np.maximum(R + S, 0.05), ztop - ZZ)) * (ZZ >= za - 0.03)
        zin = u(0.45, 0.8)
    elif kind == "cage":
        h = u(0.03, 0.07); zb = u(0.05, 0.2); zt = u(0.75, 0.95); ramp = 0.06
        env = np.clip((ZZ - zb) / ramp, 0, 1) * np.clip((zt - ZZ) / ramp, 0, 1)
        S = h * env ** 0.7
        rr = r + h
        if rng.random() < 0.65:
            pat, pw = motif_mask(rng, rr)
        else:
            pat, pw, _, _ = openwork(rng, pick(rng, ["lattice", "organic", "voronoi", "grid"]), rr)
        holes = np.clip((env - 0.75) / 0.15, 0, 1)                                  # solid attachment rings
        Ms = (1 - (1 - pat) * holes) * _soft(np.minimum(ZZ - zb, zt - ZZ) + PX)
        if not connected(np.where(ZZ > zb, Ms, 1) * (ZZ < zt) + (ZZ >= zt)):
            Ms = _soft(np.minimum(ZZ - zb, zt - ZZ) + PX) * 0
        words = SHELL_WORDS["cage"] + [f"with an outer {pick(rng, pw).replace('with ', '')} cage"]
        return np.minimum(S, R_MAX - R).clip(0), Ms, words, None
    else:
        raise ValueError(kind)
    S = np.minimum(S, R_MAX - R).clip(0)
    return S, Ms, SHELL_WORDS[kind], zin


def shell_attached(S, Ms, M):
    """Drop shell pieces that never touch the body (S < SHELL_T / 2 where the body wall exists)."""
    from scipy.ndimage import label
    if Ms.max() < 0.5:
        return Ms
    lab, n = label(Ms > 0.5)
    parent = list(range(n + 1))
    def f(a):
        while parent[a] != a: a = parent[a]
        return a
    for a, b in zip(lab[:, 0], lab[:, -1]):
        if a and b: parent[f(a)] = f(b)
    root = np.array([f(i) for i in range(n + 1)]); lab = root[lab]
    att = (S < SHELL_T / 2) & (M > 0.5) & (Ms > 0.5)
    good = set(np.unique(lab[att]).tolist()) - {0}
    return np.where(np.isin(lab, list(good)), Ms, 0.0)


# ---------------------------------------------------------------- historical decoration
MEANDER = np.array([[int(c) for c in row] for row in ["111111", "100000", "101110", "101010", "100010", "111110"]], float)


def meander_band(z0, hb, n):
    """Greek key band between z0 and z0 + hb with n repeats around; 1 = painted."""
    v = (ZZ - z0) / hb
    inb = (v >= 0) & (v < 1)
    a = (n * TT / (2 * np.pi)) % 1.0
    i = np.clip((v * 6).astype(int), 0, 5); j = np.clip((a * 6).astype(int), 0, 5)
    key = MEANDER[5 - i, j] * inb
    lines = ((np.abs(ZZ - (z0 - 0.012)) < 0.004) | (np.abs(ZZ - (z0 + hb + 0.012)) < 0.004)) * 1.0
    return np.maximum(key, lines)


def hist_material(rng, kind, R):
    u = rng.uniform
    p = cyl_points(R)
    shade = fbm(rng, p, f0=1, f1=6)[..., None]
    if kind in ("black_figure", "red_figure"):
        orange = np.array([0.80, 0.45, 0.22]); black = np.array([0.08, 0.06, 0.05])
        zf0, zf1 = u(0.35, 0.45), u(0.62, 0.72)                                   # figure frieze
        fig = np.clip(0.5 + 2.0 * fbm(rng, p * np.array([3.0, 3.0, 0.8]), f0=2, f1=9, beta=1.0), 0, 1)
        fig = (fig > 0.55) * ((ZZ > zf0 + 0.02) & (ZZ < zf1 - 0.02))
        key = meander_band(zf0 - u(0.05, 0.08), u(0.035, 0.05), int(rng.integers(10, 22)))
        rays = (ZZ < 0.22) & (ZZ > 0.06) & ((ZZ - 0.06) < 0.16 * (1 - np.abs(np.angle(np.exp(1j * 16 * TT)) / np.pi)))
        if kind == "black_figure":
            dark = np.maximum.reduce([fig * 1.0, key, rays * 1.0, (ZZ < 0.05) * 1.0, (ZZ > zf1 + 0.06) * 1.0])
            words = ["black-figure", "Greek black-figure painted", "terracotta with black-figure decoration",
                     "black-figure with a Greek key band", "ancient Greek black-figure"]
            base = "terracotta"
        else:
            light = np.maximum(((ZZ > zf0) & (ZZ < zf1)) * fig, key * 0)
            dark = 1 - np.maximum(light * 1.0, key * 1.0)
            words = ["red-figure", "Greek red-figure painted", "black glazed with red-figure decoration",
                     "red-figure with a meander band", "ancient Greek red-figure"]
            base = "black"
        c = orange * (1 - dark[..., None]) + black * dark[..., None]
        return c * (1 + 0.04 * shade), words, base
    if kind == "blue_white":
        white = np.array([0.94, 0.95, 0.95]); blue = np.array([0.10, 0.20, 0.58])
        vine = np.abs(np.sin(u(5, 9) * fbm(rng, p, f0=2, f1=7, beta=1.2))) < u(0.08, 0.14)
        flower = fbm(rng, p, f0=3, f1=10, beta=1.0) > u(1.2, 1.6)
        n = int(rng.integers(8, 16)); s = np.angle(np.exp(1j * n * TT)) / np.pi
        z0 = u(0.04, 0.1); hl = u(0.12, 0.22)
        petal_line = np.abs(ZZ - (z0 + hl * np.sqrt(np.clip(1 - s ** 2, 0, 1)))) < 0.008
        lines = np.zeros_like(ZZ, bool)
        for zl in (z0 - 0.01, z0 + hl + 0.03, u(0.78, 0.86), u(0.9, 0.95)):
            lines |= np.abs(ZZ - zl) < 0.005
        body = (ZZ > z0 + hl + 0.04) & (ZZ < 0.78)
        dark = (vine | flower) & body | petal_line & (ZZ < z0 + hl + 0.01) | lines
        if rng.random() < 0.4:
            dark |= meander_band(u(0.8, 0.86), 0.035, int(rng.integers(10, 20))) > 0.5
        c = white * (1 - dark[..., None]) + blue * dark[..., None]
        return c * (1 + 0.02 * shade), ["blue and white porcelain", "Ming style blue and white", "cobalt blue and white",
                                        "blue and white with scrolling lotus", "Chinese blue and white"], "white"
    if kind == "famille_rose":
        c = np.broadcast_to(np.array([0.95, 0.94, 0.9]), ZZ.shape + (3,)).copy()
        for colr, thr in (((0.9, 0.45, 0.6), 1.3), ((0.35, 0.6, 0.3), 1.4), ((0.95, 0.8, 0.3), 1.7), ((0.4, 0.55, 0.85), 1.8)):
            blob = fbm(rng, p, f0=3, f1=12, beta=0.9) > thr * u(0.9, 1.1)
            c[blob] = colr
        c[ZZ > 0.97] = PALETTE["gold"]
        return c * (1 + 0.02 * shade), ["famille rose porcelain", "Chinese famille rose", "enamelled famille rose",
                                        "porcelain with pink and green enamel flowers"], "white"
    if kind == "oxblood":
        red = np.array([0.55, 0.05, 0.05]); light = np.array([0.85, 0.75, 0.7])
        q = p * np.array([4.0, 4.0, 0.6])
        st = np.clip(0.5 + 0.5 * fbm(rng, q, f0=2, f1=20, beta=0.6), 0, 1)[..., None]
        rim = np.clip((ZZ - 0.93) / 0.05, 0, 1)[..., None]
        c = red * (0.75 + 0.5 * st); c = c * (1 - rim) + light * rim
        return c, ["oxblood glaze", "sang de boeuf red", "Chinese oxblood red", "copper red glaze"], "red"
    if kind == "jun":
        blue = np.array([0.55, 0.62, 0.80]); purple = np.array([0.52, 0.16, 0.36])
        sp = np.clip(fbm(rng, p, f0=2, f1=8, beta=1.0) - u(0.6, 1.2), 0, 1)[..., None]
        c = blue * (1 - sp) + purple * sp
        return c * (1 + 0.05 * shade), ["jun ware", "jun ware blue glaze with purple splashes",
                                        "lavender blue jun glaze", "Song dynasty jun ware"], "blue"
    if kind == "terra_sigillata":
        c = np.array([0.72, 0.30, 0.15]) * (1 + 0.05 * shade)
        return c, ["terra sigillata", "Roman red gloss", "Roman red slip terra sigillata", "glossy Roman redware"], "rust"
    if kind == "roman_glass":
        base = np.array([0.62, 0.80, 0.74]); iri = np.array([0.80, 0.75, 0.90])
        t = np.clip(fbm(rng, p, f0=3, f1=12) - 0.8, 0, 1)[..., None]
        c = base * (1 - t) + iri * t
        return c * (1 + 0.04 * shade), ["Roman glass", "pale aqua Roman glass", "iridescent ancient glass"], "teal"
    raise ValueError(kind)


HIST_MATS = ["black_figure", "red_figure", "blue_white", "famille_rose", "oxblood", "jun", "terra_sigillata", "roman_glass"]
GREEK_MATS = ["black_figure", "black_figure", "red_figure", "red_figure", "terracotta", "marble", "glazed"]
ROMAN_MATS = ["terra_sigillata", "terra_sigillata", "roman_glass", "terracotta", "stone"]
CHINESE_MATS = ["blue_white", "blue_white", "blue_white", "famille_rose", "oxblood", "jun", "crackle", "glazed", "glazed"]


# ---------------------------------------------------------------- sampling
FAM_GROUP_W = {"modern": 0.56, "greek": 0.2, "roman": 0.06, "chinese": 0.18}
P_SHELL_WRAP = 0.16   # petal / calla wraps and lattice cages on modern forms
P_HANDLES_MODERN = 0.06


def sample(seed, force=None):
    """force: optional dict to pin fam / surf / mat / open / rim (bool) / lean (bool) / inside (bool) /
    shell ('petals', 'calla_wrap', 'cage', or None) / handles ((kind, count) or None) for tests."""
    F = force or {}
    rng = np.random.default_rng(seed)
    u = rng.uniform
    groups = list(FAM_GROUP_W); gw = np.array([FAM_GROUP_W[g] for g in groups]); gw /= gw.sum()
    group = groups[rng.choice(len(groups), p=gw)]
    modern = [k for k in SHAPES if k not in HIST_PROFILES]
    fam = pick(rng, {"modern": modern, "greek": GREEK, "roman": ROMAN, "chinese": CHINESE}[group])
    fam = F.get("fam", fam)
    group = "greek" if fam in GREEK else "roman" if fam in ROMAN else "chinese" if fam in CHINESE else "modern"
    sk = list(SURF_W); sw = np.array([SURF_W[k] for k in sk]); sw /= sw.sum()
    surf = sk[rng.choice(len(sk), p=sw)]
    mw = np.array(MAT_W) / sum(MAT_W)
    mat = MATS[rng.choice(len(MATS), p=mw)]
    if group != "modern":   # period forms mostly get period surfaces and decoration
        surf = pick(rng, {"greek": ["smooth", "smooth", "smooth", "gadroon", "throwing"],
                          "roman": ["smooth", "smooth", "throwing", "gadroon"],
                          "chinese": ["smooth", "smooth", "smooth", "lotus_panels", "ribbed", "faceted"]}[group])
        if rng.random() < 0.8:
            mat = pick(rng, {"greek": GREEK_MATS, "roman": ROMAN_MATS, "chinese": CHINESE_MATS}[group])
    elif rng.random() < 0.06:
        mat = pick(rng, HIST_MATS)
    if surf in ("rough", "carved") and rng.random() < 0.6:
        mat = pick(rng, ["marble", "stone", "matte"])
    if fam == "slab" and "surf" not in F:
        surf = pick(rng, ["smooth", "smooth", "smooth", "throwing", "banded"])
    if fam == "lantern" and "surf" not in F and rng.random() < 0.7:
        surf = "origami"
    if surf == "origami" and "mat" not in F and rng.random() < 0.5:
        mat = pick(rng, ["paper", "paper", "matte"])
    surf = F.get("surf", surf); mat = F.get("mat", mat)
    if fam == "pebble" and rng.random() < 0.5 and "surf" not in F:
        surf = "carved"
    if fam == "calla" or (surf == "folds" and fam not in ("cylinder", "slender", "tulip", "teardrop", "bottle")):
        fam = "calla" if fam == "calla" or rng.random() < 0.7 else fam
        surf = "folds"
    # outer shell: handles for period forms, sometimes wraps / cages / handles on modern ones
    hkind, hcount = (None, 0)
    if group != "modern":
        hkind, hcount = FORM_HANDLES.get(fam, [(None, 0)])[rng.integers(len(FORM_HANDLES.get(fam, [(None, 0)])))]
    elif rng.random() < P_HANDLES_MODERN and fam not in ("calla", "pebble", "stacked"):
        hkind, hcount = pick(rng, [("vertical", 2), ("vertical", 1), ("horizontal", 2), ("lug", 2)])
    if "handles" in F:
        hkind, hcount = F["handles"] or (None, 0)
    if fam == "slab" and "handles" not in F:
        hkind, hcount = (None, 0)
    wrap = None
    if group == "modern" and hkind is None and fam != "slab":
        pw = P_SHELL_WRAP * (2.5 if fam in ("tulip", "calla", "bell", "flared", "slender", "cylinder") else 1)
        if rng.random() < pw:
            wrap = pick(rng, ["petals", "petals", "calla_wrap", "cage", "cage"])
    wrap = F.get("shell", wrap)
    if wrap and "handles" not in F:
        hkind, hcount = (None, 0)
    if wrap in ("petals", "calla_wrap") and surf in ("folds", "star", "lowpoly", "carved", "rough"):
        surf = "smooth"
    open_kind = None
    p_open = P_OPEN if group == "modern" else 0.04
    if fam not in ("pebble", "calla", "slab") and surf not in ("folds", "origami") and wrap is None and rng.random() < p_open:
        ow = np.array(OPEN_W) / sum(OPEN_W)
        open_kind = OPEN_KINDS[rng.choice(len(OPEN_KINDS), p=ow)]
        if surf in ("rough", "carved", "hammered", "faceted", "twisted_faceted"):
            surf = pick(rng, ["smooth", "smooth", "fins", "soft_spiral"])
        if rng.random() < 0.4 and "mat" not in F and group == "modern":
            mat = "matte"
    if "open" in F:
        open_kind = F["open"]

    r = profile(rng, fam)
    lip = None
    if group == "modern" and fam not in ("pebble", "cylinder", "tulip", "stacked") and rng.random() < 0.35:
        lip = pick(rng, ["flared", "rolled"])
        w = u(0.03, 0.07)
        bump = np.clip((ZS - (1 - w)) / w, 0, 1)
        r = r + (u(0.02, 0.05) * bump ** 2 if lip == "flared" else u(0.012, 0.02) * np.sin(np.pi * bump))
    m = surface(rng, surf, r)
    surf_w = surface_words(rng, surf)
    over = None
    if (F.get("overlay") or (F.get("overlay") is None and group == "modern" and rng.random() < P_OVERLAY)) \
            and surf not in ("folds", "star", "carved") and fam != "calla":
        ok_ = [k for k in OVERLAY_W if k != surf]
        ow_ = np.array([OVERLAY_W[k] for k in ok_]); ow_ /= ow_.sum()
        over = ok_[rng.choice(len(ok_), p=ow_)]
        sc = 0.6 if over in ("fins", "layered") else 1.0
        m = m + sc * surface(rng, over, r)
        over_w = surface_words(rng, over)
    ell = 1.0
    if fam == "pebble":
        ell = u(0.3, 0.55)
    elif fam == "moon_flask":
        ell = u(0.45, 0.65)
    elif rng.random() < 0.08:
        ell = u(0.75, 0.9)
    ellf = ell / np.sqrt((ell * np.cos(TT)) ** 2 + np.sin(TT) ** 2)
    if fam in ("cong", "fanghu"):   # square cross-section through the body, round collars on the cong
        sq = 1 / np.maximum(np.abs(np.cos(TT)), np.abs(np.sin(TT)))
        blend = np.clip((ZZ - 0.07) / 0.02, 0, 1) * np.clip((0.93 - ZZ) / 0.02, 0, 1) if fam == "cong" else np.clip((0.93 - ZZ) / 0.05, 0, 1)
        ellf = ellf * (1 + (sq / 1.12 - 1) * blend)
    slab = None
    if fam == "slab":               # rounded-rectangle body section, round neck above the shoulder
        th_ = u(0.3, 0.55); pw = u(5, 10); zs = _STASH["slab_zs"]
        se = 1 / ((np.abs(np.cos(TT)) / th_) ** pw + np.abs(np.sin(TT)) ** pw) ** (1 / pw)
        body = np.clip((zs - ZZ) / 0.012, 0, 1)
        ellf = ellf * (1 + (se - 1) * body)
        slab = (th_, zs)
    if fam == "oinochoe":           # trefoil mouth: pinched into three lobes at the rim
        tre = np.clip((ZZ - 0.88) / 0.12, 0, 1) ** 1.5
        ellf = ellf * (1 + 0.28 * tre * np.cos(3 * (TT - u(0, 2 * np.pi))))
    lean = None
    if fam in ("teardrop", "ovoid", "slender", "bottle", "cylinder", "pear", "barrel") and (F.get("lean") or (F.get("lean") is None and rng.random() < 0.12)):
        d = u(0.2, 0.55) * np.sin(np.pi * (ZS * u(0.7, 1.3) + u(-0.3, 0.3)))
        d = d[:, None] * r[:, None]; th0 = u(0, 2 * np.pi)
        ct = np.cos(TT - th0); st = np.sin(TT - th0)
        Rl = d * ct + np.sqrt(np.maximum(r[:, None] ** 2 - (d * st) ** 2, 1e-6))
        ellf = ellf * Rl / r[:, None]
        lean = pick(rng, ["asymmetric organic", "leaning organic", "curved asymmetric", "organic sculptural"])
    M = np.ones((Z, T)); ok = None; relief = 0.0
    if open_kind:
        M, ow, _, relief = openwork(rng, open_kind, r)
        ok = pick(rng, ow)
    rim = None; flare = 0.0
    if surf == "folds" and rng.random() < 0.75:   # petal tips on the folds, taller than before
        lobe = _STASH["lobe"] / max(_STASH["lobe"].max(), 1e-6)
        top = 1 - u(0.25, 0.5) * (1 - lobe)
        M = np.minimum(M, np.clip(0.5 + (top - ZZ) / PX, 0, 1)); rim = pick(rng, ["petal tips", "leaf-shaped petals", "pointed petal top"])
    elif wrap is None and fam != "slab" and (F.get("rim") or (F.get("rim") is None and group == "modern" and ((fam == "tulip" and rng.random() < 0.6) or rng.random() < P_RIM))):
        Mr, rw = petal_rim(rng)
        M = np.minimum(M, Mr); rim = pick(rng, rw)
        if fam in ("tulip", "bell", "flared", "ovoid", "urn", "cylinder") and any(k in rim for k in ("petal", "scallop", "wave")) and rng.random() < 0.6:
            flare = u(0.12, 0.4)     # petals curl outwards (flared tulip crown)
    if surf == "origami" and wrap is None and rim is None and rng.random() < 0.7:   # zigzag pleated rim
        n_, nr_, z0_ = _STASH["origami"]
        ph1 = 0.5 * abs(((nr_ + z0_) % 1) * 2 - 1) if nr_ else 0
        tri = np.abs(((n_ * TT / (2 * np.pi) + ph1) % 1) * 2 - 1)
        top = 1 - u(0.02, 0.05) * tri
        M = np.minimum(M, np.clip(0.5 + (top - ZZ) / PX, 0, 1)); rim = pick(rng, ["zigzag pleated rim", "pointed pleat rim", "zigzag rim"])
    slab_relief = 0.0
    if slab is not None:             # see-through window on both broad faces + concentric rectangular ridges
        th_, zs = slab
        Rb = r[:, None] * ellf
        yl = Rb * np.sin(TT); xf = Rb * np.cos(TT)
        bw = float(np.median(r[ZS < zs]))                                  # half-width of the broad face
        face = np.clip((np.abs(xf) / (th_ * bw) - 0.75) / 0.1, 0, 1) * (ZZ < zs - 0.04)
        zc = u(0.3, 0.55) * zs; wh = u(0.1, 0.32) * zs; ww = min(u(0.15, 0.45) * bw, wh * u(0.5, 1.6))
        wh = min(wh, zc - 0.08, zs - 0.08 - zc); ww = min(ww, 0.7 * bw)
        dr = np.maximum(np.abs(yl) - ww, (np.abs(ZZ - zc) - wh))          # rectangular distance, 0 on the window edge
        window = rng.random() < 0.8
        if window:
            M = np.minimum(M, 1 - face * np.clip(0.5 - dr / PX, 0, 1))
        ridges = rng.random() < 0.7
        if ridges:
            k = int(rng.integers(5, 14)); per = u(0.012, 0.022)
            band = np.clip((k * per - dr) / 0.01, 0, 1) * (dr > 0)
            slab_relief = u(0.012, 0.025) * (0.5 + 0.5 * np.cos(2 * np.pi * dr / per)) * band * face
        sw_ = []
        if window:
            sw_.append(pick(rng, ["with a see-through window", "with a rectangular hole through the middle", "with a hollow centre",
                                  "with an open window", "donut-style"] + (["with a square window"] if abs(ww - wh) < 0.05 else [])))
        if ridges:
            sw_.append(pick(rng, ["with concentric rectangular ridges", "with framed ridges", "with stepped ridges around it"]))
        sw_.append(pick(rng, ["with a round neck", "with a cylinder neck", "with a short neck", ""]))
        ok = " and ".join(w.replace("with ", "", 1) if i else w for i, w in enumerate(x for x in sw_ if x)) or None
        if ok and ok.startswith("donut-style and "):
            ok = "donut-style with " + ok[len("donut-style and "):]
    if not connected(M):                      # never train on a design that would fall apart
        M = np.ones((Z, T)); ok = None; rim = None; relief = 0.0; open_kind = None; flare = 0.0
    R = np.clip(r[:, None] * ellf * (1 + m + relief + slab_relief) * (1 + flare * np.clip((ZZ - 0.72) / 0.28, 0, 1) ** 2), R_MIN, R_MAX)

    S = np.zeros((Z, T)); Ms = np.zeros((Z, T)); shell_words = None
    if hkind:
        S, Ms, shell_words = handles(rng, hkind, hcount, r, R)
    elif wrap:
        S, Ms, shell_words, zin = shell_wrap(rng, wrap, r, R)
        if zin is not None:                    # inner vase stops below the petal tips
            M = np.minimum(M, np.clip(0.5 + (zin - ZZ) / PX, 0, 1))
    Ms = shell_attached(S, Ms, M)
    if Ms.max() < 0.5:
        S[:] = 0; Ms[:] = 0; shell_words = None; hkind = None; wrap = None
    S = S * (Ms > 0.02)

    C, matw, _ = material(rng, mat, R)
    C = np.clip(C, 0, 1)
    Cin = C.copy(); inside = None
    if F.get("inside") or (F.get("inside") is None and rng.random() < 0.2):   # contrasting interior glaze
        inside = pick(rng, [k for k in PALETTE if k != "gold"])
        Cin = np.broadcast_to(col(inside) * (1 + 0.03 * fbm(rng, cyl_points(R), f0=1, f1=6)[..., None]), C.shape).copy()
    caption = make_caption(rng, fam, surf, matw, R, ok, surf_w)
    if over:
        ow2 = over_w if over_w.startswith("with") else "with " + over_w + (" texture" if over not in ("fins",) else "")
        added = ow2 if ow2.startswith("with a ") else ow2.replace("with ", "with added ", 1)
        caption += pick(rng, [f" {ow2}", f" {ow2} on top", f", overlaid {ow2}", f" {added}"])
    if lean:
        caption = f"{lean} {caption}" if rng.random() < 0.6 else caption.replace(" vase", f" {lean} vase", 1)
    if shell_words:
        sw_ = pick(rng, shell_words)
        if wrap in ("petals", "calla_wrap") and rng.random() < 0.4:
            caption = pick(rng, ["lily vase ", "flower vase ", "white lily vase " if mat == "matte" else "lily vase "]) + sw_ + ", " + caption
        else:
            caption += (" " + sw_) if sw_.startswith("with") else f", {sw_}"
    if inside:
        caption += pick(rng, [f" with a {inside} interior", f" with a {inside} glazed inside", f", {inside} inside",
                              f" with a {inside} inside"])
    if rim:
        caption += (" " + rim) if rim.startswith("with") else pick(rng, [f" with a {rim}", f", {rim}"])
        if flare > 0.2 and rng.random() < 0.6:
            caption += pick(rng, [" flaring outwards", " with petals curling outwards", " with a flared crown"])
    if lip and rng.random() < 0.6:
        caption += pick(rng, [f" with a {lip} lip", f" with a {lip} rim"])
    caption = re.sub(r"\ba ([aeiou])", r"an \1", caption)
    x = np.concatenate([R[None], C.transpose(2, 0, 1), M[None], np.clip(Cin, 0, 1).transpose(2, 0, 1),
                        np.clip(S / S_SCALE, 0, 1)[None], Ms[None]]).astype(np.float32)
    return x, caption, dict(fam=fam, group=group, surf=surf, mat=mat, lip=lip, ell=ell, open=open_kind, rim=rim,
                            lean=lean, inside=inside, handles=(hkind, hcount) if hkind else None, shell=wrap, overlay=over)


def form_hint(rng):
    return False


def make_caption(rng, fam, surf, matw, R, ok=None, sw=None):
    shape = pick(rng, SHAPES[fam])
    sw = sw or pick(rng, SURFACES[surf])
    mw = pick(rng, matw)
    aspect = 1.0 / (2 * R.max())
    size = ""
    if fam not in ("slender", "squat"):
        if aspect > 2.2 and rng.random() < 0.4: size = "tall slender "
        elif aspect > 2.6 and rng.random() < 0.5: size = "tall "
        elif aspect < 1.3 and rng.random() < 0.5: size = "wide "
    parts = {"shape": shape, "surf": sw, "mat": mw}
    keep = [k for k in parts if rng.random() < 0.85] or ["shape"]
    if surf == "throwing" and "surf" in keep and form_hint(rng):
        pass
    if surf == "smooth" and "surf" in keep and rng.random() < 0.6:
        keep.remove("surf")
    if not keep:
        keep = ["shape"]
    post = ""
    if "surf" in keep and sw.startswith("with"):   # "with raised stars" goes after the noun
        keep.remove("surf"); post = " " + sw
    form = rng.integers(3)
    adj_order = [k for k in ["mat", "surf", "shape"] if k in keep]
    if rng.random() < 0.35:
        rng.shuffle(adj_order)
    if form == 0 or "surf" not in keep or surf in ("smooth", "rough", "hammered", "carved", "throwing"):
        txt = " ".join(parts[k] for k in adj_order)
        txt = f"{size}{txt} vase"
    elif form == 1:
        rest = " ".join(parts[k] for k in adj_order if k != "surf")
        txt = f"{size}{rest} vase with a {sw} surface".replace("with a with", "with")
    else:
        rest = " ".join(parts[k] for k in adj_order if k != "mat")
        txt = f"{size}{rest} vase in {mw}" if "mat" in keep else f"{size}{rest} vase"
    txt += post
    if ok:
        if ok.startswith("with"):
            txt = f"{txt} {ok}"
        elif rng.random() < 0.5:
            txt = f"{txt} with {ok} walls"
        else:
            txt = f"{ok} {txt}"
    txt = " ".join(txt.split())
    txt = txt.replace("vase vase", "vase")
    if rng.random() < 0.7:   # "amphora vase" -> "amphora", "jar vase" -> "jar" ...
        txt = re.sub(r"\b(jar|jug|flask|cup|bottle|pot|bowl|beaker|krater|hydria|kantharos|skyphos|lekythos|oinochoe|pelike|"
                     r"stamnos|loutrophoros|aryballos|unguentarium|olla|amphora|cong|meiping|fanghu|yuhuchunping|"
                     r"tianqiuping|suantouping|bianhu|rouleau) vase\b", r"\1", txt)
    if rng.random() < 0.3:
        txt = pick(rng, ["a ", "an elegant ", "a handmade ", "a decorative "]) + txt
    return txt


# ---------------------------------------------------------------- mesh export
def to_mesh(x, wall=0.018, base=0.035, height_mm=None, voxel=None, hires=None):
    """Watertight mesh from a map. 4 channels or an all-solid mask: exact parametric hollow mesh.
    With openings (mask channel < 0.5 somewhere): marching cubes on a voxel field, also closed.
    hires: optional {"M": wall mask, "Mh": shell mask} on a finer grid (cutouts.program) read in place of x[4] / x[9];
    if that mesh comes out in more than one piece, the repaired low-res masks are used instead."""
    has_shell = x.shape[0] >= 10 and (x[9] > 0.5).any()
    if (x.shape[0] > 4 and (x[4] < 0.5).any()) or has_shell:
        x = x.copy()
        if has_shell:
            x[8] = np.minimum(np.clip(x[8], 0, 1), (R_MAX - np.clip(x[0], R_MIN, R_MAX)) / S_SCALE)
        if hires:
            m = to_mesh_open(x, wall, base, height_mm, voxel, hires=hires)
            if m.is_watertight and len(m.split(only_watertight=False)) == 1:
                return m
        x[4] = repair_mask(x[4])
        if has_shell:
            x[9] = shell_attached(x[8] * S_SCALE, x[9], x[4])
        return to_mesh_open(x, wall, base, height_mm, voxel)
    m = to_mesh_solid(x[:4], wall, base, height_mm)
    if x.shape[0] >= 8:   # recolour the cavity faces with the interior colour
        nz, nt = x.shape[1:]; kb = int(np.searchsorted(np.linspace(0, 1, nz), base))
        cin = (np.clip(x[5:8, kb:].transpose(1, 2, 0), 0, 1).reshape(-1, 3) * 0.85 * 255).astype(np.uint8)
        vc = m.visual.vertex_colors.copy(); nO = nz * nt
        vc[nO:nO + len(cin), :3] = cin
        m.visual.vertex_colors = vc
    return m


def to_mesh_open(x, wall=0.018, base=0.035, height_mm=None, voxel=None, max_faces=400_000, hires=None):
    import trimesh
    from scipy.ndimage import map_coordinates
    from skimage.measure import marching_cubes
    R = np.clip(x[0], R_MIN, R_MAX).astype(np.float64)
    M = x[4].astype(np.float64)
    Cm = np.clip(x[1:4], 0, 1)
    nz, nt = R.shape
    h = voxel or wall / 4.5          # ~4.5 voxels across the wall
    shell = x.shape[0] >= 10 and (x[9] > 0.5).any()
    if shell:
        Sh = (np.clip(x[8], 0, 1) * S_SCALE).astype(np.float64); Mh = x[9].astype(np.float64)
    ext = (R + (Sh * (Mh > 0.5) if shell else 0)).max() + SHELL_T + 3 * h
    xs = np.arange(-ext, ext + h, h); zs = np.arange(-2 * h, 1 + 3 * h, h)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    rho = np.sqrt(X ** 2 + Y ** 2); th = np.mod(np.arctan2(Y, X), 2 * np.pi)
    ti = th / (2 * np.pi) * nt
    F = np.empty((len(xs), len(xs), len(zs)), np.float32)

    def look(ch, zi):
        return map_coordinates(ch, [np.full_like(ti, zi), ti], order=1, mode="grid-wrap")

    hires = hires or {}
    Mf = hires.get("M"); Mhf = hires.get("Mh")

    def look_f(ch, z):   # a mask on its own (finer) grid
        fz, ft = ch.shape
        return map_coordinates(ch, [np.full_like(ti, np.clip(z, 0, 1) * (fz - 1)), th / (2 * np.pi) * ft], order=1, mode="grid-wrap")

    # radial wall thickness that gives `wall` along the surface normal: steep ledges (flat shoulders, kinks) need
    # more, or the neck comes apart from the body; dilate along z so both sides of a step get it
    from scipy.ndimage import maximum_filter
    gz = np.abs(np.gradient(R, axis=0)) * (nz - 1)
    Wr = np.minimum(wall * np.sqrt(1 + gz ** 2), 8 * wall)
    Wr = maximum_filter(Wr, size=(3, 1), mode=("nearest", "wrap"))

    for k, z in enumerate(zs):
        zi = np.clip(z, 0, 1) * (nz - 1)
        Rk = look(R, zi); Wk = look(Wr, zi)
        Mk = look(M, zi) if Mf is None else look_f(Mf, z)
        f_out = Rk - rho                                 # >0 inside the outer surface
        f_in = rho - (Rk - Wk)                           # >0 outside the cavity
        f_mask = (Mk - 0.5) * (2.0 / nz)                 # >0 where the wall exists (edge at Mk = 0.5 either way)
        f_wall = np.minimum(np.minimum(f_out, f_in), f_mask)
        f_base = np.minimum(f_out, base - z)
        f = np.maximum(f_wall, f_base)
        if shell:   # thin sheet at R + S, where the shell mask is on
            Sk = look(Sh, zi); Mhk = look(Mh, zi) if Mhf is None else look_f(Mhf, z)
            f_sh = np.minimum(SHELL_T / 2 - np.abs(rho - Rk - Sk), (Mhk - 0.5) * (2.0 / nz))
            f = np.maximum(f, f_sh)
        f = np.minimum(f, np.minimum(z, 1 - z))          # cap at z = 0 and z = 1
        F[:, :, k] = f
    F = np.pad(F, 1, constant_values=-1.0)
    mesh = None
    for lvl in (0.0, 1e-5, -1e-5, 3e-5):
        v, faces, _, _ = marching_cubes(F, lvl, spacing=(h, h, h))
        v = v - h + np.array([-ext, -ext, zs[0]])
        cand = trimesh.Trimesh(v, faces[:, ::-1], process=True)   # outward normals for f > 0 inside
        parts = cand.split(only_watertight=False)
        big = [p for p in parts if len(p.faces) > 0.01 * len(cand.faces)]   # drop stray voxel specks
        cand = trimesh.util.concatenate(big) if len(big) > 1 else big[0]
        mesh = cand
        if cand.is_watertight:
            break
    if len(mesh.faces) > max_faces:
        try:
            import fast_simplification
            v2, f2 = fast_simplification.simplify(mesh.vertices, mesh.faces, 1 - max_faces / len(mesh.faces))
            m2 = trimesh.Trimesh(v2, f2, process=True)
            if m2.is_watertight:
                mesh = m2
        except ImportError:
            pass
    # vertex colours from the map, darker inside
    P = mesh.vertices
    th = np.mod(np.arctan2(P[:, 1], P[:, 0]), 2 * np.pi) / (2 * np.pi) * nt
    zi = np.clip(P[:, 2], 0, 1) * (nz - 1)
    c = np.stack([map_coordinates(Cm[i], [zi, th], order=1, mode="grid-wrap") for i in range(3)], 1)
    rr = np.sqrt(P[:, 0] ** 2 + P[:, 1] ** 2)
    Rv = map_coordinates(R, [zi, th], order=1, mode="grid-wrap")
    ins = (rr < Rv - wall / 2)[:, None] & (P[:, 2:3] > base)
    if x.shape[0] >= 8:
        ci = np.stack([map_coordinates(np.clip(x[5 + i], 0, 1), [zi, th], order=1, mode="grid-wrap") for i in range(3)], 1)
        c = np.where(ins, ci * 0.85, c)
    else:
        c = np.where(ins, c * 0.55, c)
    if height_mm:
        mesh.apply_scale(height_mm)
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=(np.clip(c, 0, 1) * 255).astype(np.uint8))
    return mesh


def to_mesh_solid(x, wall=0.018, base=0.035, height_mm=None):
    """Watertight hollow vase mesh with vertex colours from a 4xZxT map."""
    import trimesh
    R = np.clip(x[0], R_MIN, R_MAX).astype(np.float64)
    Cm = np.clip(x[1:4].transpose(1, 2, 0), 0, 1)
    nz, nt = R.shape
    zs = np.linspace(0, 1, nz)
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    kb = int(np.searchsorted(zs, base))
    Ri = np.maximum(R - wall, 0.004)

    verts, cols, faces = [], [], []

    def ring(rad, z):
        return np.stack([rad * ct, rad * st, np.full(nt, z)], 1)

    outer = [ring(R[k], zs[k]) for k in range(nz)]
    inner = [ring(Ri[k], zs[k]) for k in range(kb, nz)]
    O = np.concatenate(outer); I = np.concatenate(inner)
    nO, nI = len(O), len(I)
    V = np.concatenate([O, I, [[0, 0, 0]], [[0, 0, zs[kb]]]])
    cO = Cm.reshape(-1, 3); cI = (Cm[kb:] * 0.55).reshape(-1, 3)
    Cc = np.concatenate([cO, cI, [Cm[0].mean(0)], [Cm[kb].mean(0) * 0.55]])
    cb, ci = nO + nI, nO + nI + 1

    def grid(off, rows, flip):
        F = []
        for k in range(rows - 1):
            for j in range(nt):
                a = off + k * nt + j; b = off + k * nt + (j + 1) % nt
                c = a + nt; d = b + nt
                F += [[a, b, d], [a, d, c]] if not flip else [[a, d, b], [a, c, d]]
        return F

    F = grid(0, nz, False)                       # outer wall, outward normals
    F += grid(nO, nz - kb, True)                 # inner wall, normals into cavity
    top_o = (nz - 1) * nt; top_i = nO + (nz - kb - 1) * nt
    for j in range(nt):                           # rim
        a, b = top_o + j, top_o + (j + 1) % nt
        c, d = top_i + j, top_i + (j + 1) % nt
        F += [[a, b, d], [a, d, c]]
    for j in range(nt):                           # outer bottom disk
        F.append([cb, (j + 1) % nt, j])
    for j in range(nt):                           # cavity floor
        a, b = nO + j, nO + (j + 1) % nt
        F.append([ci, a, b])
    scale = 1.0 if height_mm is None else height_mm
    V = V[:, [0, 1, 2]] * scale
    mesh = trimesh.Trimesh(V, np.array(F), vertex_colors=(np.clip(Cc, 0, 1) * 255).astype(np.uint8), process=False)
    return mesh


if __name__ == "__main__":
    import sys
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 10):
        x, cap, meta = sample(s)
        print(s, meta, "|", cap)
