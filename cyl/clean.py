"""Final clean-up applied to every design (after postproc.symmetrize):
  1. no holes   -- wall openings below the rim are filled (rim cuts such as petal / zigzag rims stay); if the\n                   prompt asks for a hole pattern it is then drawn by function (cutouts.py), never by the model
  2. no handles -- handles are removed; wide shells (petal / calla wraps, cages) are merged into the wall
  3. smoothing  -- the radius map is Gaussian-smoothed (wraps round in theta), which irons out lumps and
                   bumpy noise from the sampler; colours are left as they are."""
import numpy as np
from scipy.ndimage import gaussian_filter
import cutouts

SIGMA = 1.5          # pixels of the 128 x 128 map (~1.2 % of the height / ~4 deg around)


SIGMA_SHAPE = 0.8    # along the height for the round shape: keeps throwing lines / ridges, removes ripples


def smooth(x, sigma=SIGMA):
    """Smooth without losing designed relief. R = round shape (theta harmonics 0..2) + detail. A repeating detail
    (ribs, flutes, lobes, k-fold facets) keeps only its own harmonics, so the ribs stay but come out clean and
    round; a non-repeating detail (grain, lumps, sampler noise) is blurred by sigma. The round shape is smoothed
    lightly along the height so throwing lines and ridges survive."""
    from postproc import _keep_harmonics, _rib_band, _apply_band
    x = x.copy()
    if sigma <= 0:
        return x
    R = x[0]
    low = _keep_harmonics(R, 10 ** 6, keep_low=2); det = R - low
    band = _rib_band(det)
    if band is not None:
        det = gaussian_filter(_apply_band(det, band), sigma=(min(sigma, max(1.0, SIGMA_SHAPE)), 0), mode=("nearest", "wrap"))
    else:
        det = gaussian_filter(det, sigma=(sigma, sigma), mode=("nearest", "wrap"))
    low = gaussian_filter(low, sigma=(min(sigma, SIGMA_SHAPE), 0), mode=("nearest", "wrap"))
    x[0] = low + det
    return x


WRAP_COVER = 0.4     # a shell piece covering at least this share of the way round (over its height) is a wrap


def _pieces(Ms):
    """Connected shell pieces, joined across the theta seam."""
    from scipy.ndimage import label
    lab, n = label(Ms)
    parent = list(range(n + 1))
    def f(a):
        while parent[a] != a: a = parent[a]
        return a
    for a, b in zip(lab[:, 0], lab[:, -1]):
        if a and b: parent[f(a)] = f(b)
    root = np.array([f(i) for i in range(n + 1)])
    return root[lab]


def no_handles(x):
    """Remove handles, keep wraps. Narrow shell pieces (handles, lugs) are dropped. Wide ones (petal / calla wraps
    around an inner vase, cages) are merged into the body: the wall is pushed out to the shell and, above the
    inner vase, the shell's own outline (e.g. petal tips) becomes the wall. One solid layer, no gap."""
    x = x.copy()
    if x.shape[0] < 10:
        return x
    Ms = x[9] > 0.5
    if Ms.any():
        import vasegen as V
        lab = _pieces(Ms); Z, T = Ms.shape
        W = np.zeros_like(Ms)
        for k in np.unique(lab[lab > 0]):
            p = lab == k; rows = np.where(p.any(1))[0]
            if p.sum() >= WRAP_COVER * T * len(rows):
                W |= p
        if W.any():
            S = np.clip(x[8], 0, None) * V.S_SCALE
            O = np.zeros_like(S)
            for z in np.where(W.any(1))[0]:
                O[z] = np.where(W[z], S[z], np.median(S[z][W[z]]))   # close the gaps between petals
            O = gaussian_filter(O, sigma=(1.0, 1.0), mode=("nearest", "wrap"))
            x[0] = np.clip(x[0] + O, V.R_MIN, V.R_MAX)
            x[4] = np.maximum(x[4], W.astype(x.dtype))                 # petal tips above the inner vase
    x[8] = 0.0; x[9] = 0.0
    return x


def _wrapped(x):
    """True if the design has a wide outer shell (petal / calla wrap) that no_handles merges into the wall."""
    if x.shape[0] < 10 or not (x[9] > 0.5).any():
        return False
    lab = _pieces(x[9] > 0.5); T = x.shape[2]
    for k in np.unique(lab[lab > 0]):
        p = lab == k; rows = np.where(p.any(1))[0]
        if p.sum() >= WRAP_COVER * T * len(rows):
            return True
    return False


WRAP_SIGMA = 3.5     # lily / calla wraps: much smoother petals (surface noise and the merged seam)
WRAP_SHAPE = 3.5     # ... and along the height (irons out horizontal ripples on the wrapped body)
RIM_SIGMA = 1.5      # columns: smooths the outline of petal / zigzag / slanted rims
RES = 4              # fine grid for the rim outline the mesher reads


def smooth_rim(x, res=RES, sig=RIM_SIGMA):
    """Smooth rim outline. The open-from-the-top depth per column is smoothed around the vase and redrawn on a
    res-times finer grid, so petal tips are clean curves instead of 128-px steps. -> (x, hires or None)."""
    from scipy.ndimage import gaussian_filter1d
    import vasegen as V
    if x.shape[0] < 5:
        return x, None
    depth = cutouts._rim(x[4])
    if depth.max() <= 0:
        return x, None
    depth = gaussian_filter1d(depth, sig, mode="wrap")
    Zr, Tr = V.Z * res, V.T * res
    dh = np.interp(np.arange(Tr) / res, np.arange(V.T + 1), np.r_[depth, depth[0]])
    zz = np.linspace(0, 1, Zr)[:, None]
    M = np.clip(0.5 + ((1 - dh)[None, :] - zz) / (0.5 * V.PX), 0, 1)
    x = x.copy(); x[4] = M[::res, ::res].astype(x.dtype)
    return x, {"M": M}


def clean(x, prompt=None, sigma=SIGMA, seed=0):
    """-> (x, hires). Solid, handle-free and smoothed; when the prompt asks for a hole pattern (cut-outs, slices,
    spirals, stars ...), that pattern is drawn by function on the solid wall (cutouts.program), not by the model.
    hires (or None) goes to vasegen.to_mesh(x, hires=hires)."""
    global SIGMA_SHAPE
    wrap = _wrapped(x)
    x = cutouts.solid(no_handles(x))
    keep = SIGMA_SHAPE
    if wrap:
        SIGMA_SHAPE = WRAP_SHAPE; sigma = max(sigma, WRAP_SIGMA)
    try:
        x = smooth(x, sigma)
    finally:
        SIGMA_SHAPE = keep
    x, hires = smooth_rim(x)
    if prompt and cutouts.parse(prompt):
        x2, h2, _ = cutouts.program(x, prompt, seed=seed)
        if h2 is not None:
            return x2, h2
    return x, hires
