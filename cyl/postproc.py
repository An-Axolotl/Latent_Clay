"""Clean-up applied to every sampled map before rendering / meshing.

Rules (all on the cylinder map, rows = z bottom->top, cols = theta, periodic):
  1. Symmetric holes: the hole pattern is made exactly k-fold rotationally symmetric. k is the
     dominant angular frequency of the holes. With a clear period, one sector is tiled k times.
     With no clear period (random voronoi or bubble holes), k comes from the hole count. That
     sector is also mirrored, so each hole cell is symmetric.
  2. Symmetric rim: petal, scallop or wave cuts at the top get the same treatment. The cut depth
     d(theta) keeps only harmonics that are multiples of its own dominant k.
  3. Symmetric relief: ribs, facets and fins in the radius keep only harmonics 0-2 (the overall
     shape, lean and ellipse) plus multiples of k. When there is no clear period, the noise is
     smoothed and damped instead.
  4. Smoothing: light Gaussian smoothing of the radius and the mask, so struts and hole edges
     are clean. Then the mask is re-sharpened.
  5. Connectivity: vasegen.repair_mask keeps the wall in one piece (last, after the steps above).
"""
import numpy as np
from scipy.ndimage import gaussian_filter, label

import vasegen


def _spec_k(a, kmin, kmax):
    """Angular period of a (rows x T). c(k) is the correlation of the pattern with itself rotated
    by 1/k turn: sum_n P[n] cos(2 pi n / k) / sum_n P[n]. A true k-fold pattern gives c = 1, and
    so do its divisors, so take the largest k close to the best. Returns k and c(k)."""
    F = np.fft.rfft(a - a.mean(1, keepdims=True), axis=1)
    P = (np.abs(F) ** 2).sum(0); P[0] = 0
    n = np.arange(len(P)); w = np.where((n == 0) | (n == len(P) - 1), 1, 2)   # rfft double count
    tot = max((w * P).sum(), 1e-12)
    c = {k: (w * P * np.cos(2 * np.pi * n / k)).sum() / tot for k in range(kmin, kmax + 1)}
    best = max(c.values())
    k = max(k for k, v in c.items() if v >= best - 0.15 * abs(best))   # also when every c(k) < 0
    return k, c[k]


def _rib_band(det, nmin=3, nmax=60, share_min=0.4):
    """Repeating relief (ribs, flutes, lobes): the theta frequency with the most power and its neighbours
    (+-1, also around 2x). Returns the boolean rfft mask to keep, or None if the relief does not repeat."""
    F = np.fft.rfft(det, axis=1); P = (np.abs(F) ** 2).sum(0); n = np.arange(len(P))
    P[:nmin] = 0
    if P.sum() <= 0:
        return None
    k = int(np.argmax(np.where(n <= nmax, P, 0)))
    keep = (np.abs(n - k) <= 1) | (np.abs(n - 2 * k) <= 2)
    return keep if P[keep].sum() / P.sum() >= share_min else None


def _apply_band(a, keep):
    F = np.fft.rfft(a, axis=1); F[:, ~keep] = 0
    return np.fft.irfft(F, n=a.shape[1], axis=1)


def _keep_harmonics(a, k, keep_low=0):
    """Keep theta harmonics 0..keep_low and the multiples of k."""
    F = np.fft.rfft(a, axis=1); n = np.arange(F.shape[1])
    F[:, (n > keep_low) & (n % k != 0)] = 0
    return np.fft.irfft(F, n=a.shape[1], axis=1)


def _tile(a, k, o, mirror):
    """Exact k-fold copy of the sector [o, o + T/k), optionally mirrored within the sector."""
    T = a.shape[1]; L = T / k
    u = np.mod(np.arange(T), L)
    if mirror:
        u = np.minimum(u, L - u)          # each cell symmetric about its sector centre
    src = (o + u) % T
    lo = np.floor(src).astype(int); w = src - lo
    return a[:, lo] * (1 - w) + a[:, (lo + 1) % T] * w


def _wrap_smooth(a, s):
    return gaussian_filter(a, sigma=s, mode=("nearest", "wrap"))


def symmetrize(x, smooth=0.8, relief=True, holes=True, rim=True):
    x = np.asarray(x, np.float32).copy()
    Z, T = x.shape[1:]
    if x.shape[0] > 4 and holes and (x[4] < 0.5).any():
        m = np.clip(x[4], 0, 1)
        # split off rim cuts: open regions that touch the top row
        # rim cut = the open run from the top row down in each column (holes below the first
        # wall pixel stay holes, even when a lattice hole touches the cut)
        op = (m < 0.5)[::-1]
        depth = np.where(op.all(0), Z, np.argmin(op, axis=0))
        top = np.arange(Z)[:, None] >= (Z - depth)[None]
        mi = np.where(top, 1.0, m)                       # interior holes only
        rows = (mi < 0.5).any(1)
        if rows.any():
            k, share = _spec_k(1 - mi[rows], 3, 24)
            if share < 0.5:    # random holes: pick k from the number of holes per ring
                nh = label(mi < 0.5)[1]; nring = max(1, int(round(rows.sum() / max(1, Z // 12))))
                k = int(np.clip(round(nh / nring), 3, 16))
            wall = mi[rows].mean(0)                      # cut sectors through the wall, not a hole
            L = T / k
            sc = [wall[o] + np.interp((o + L) % T, np.arange(T + 1), np.r_[wall, wall[0]]) for o in range(T)]
            o = int(np.argmax(sc))
            mi = _tile(mi, k, o, mirror=share < 0.5)
        if top.any():
            d = depth.astype(np.float64)[None]             # cut depth per column
            kr, _ = _spec_k(d, 1, 16)
            d = _keep_harmonics(_wrap_smooth(d, (0, 1.0)), kr)[0]
            cut = np.arange(Z)[:, None] >= (Z - np.clip(d, 0, Z))[None]
            mi = np.where(cut, 0.0, mi)
        if smooth:   # light, so 1-2 px holes of fine lattices survive
            mi = _wrap_smooth(mi, 0.5 * smooth)
            mi = np.clip((mi - 0.5) * 3 + 0.5, 0, 1)
        x[4] = mi
    if relief:
        R = x[0]
        low = _keep_harmonics(R, 10 ** 6, keep_low=2)   # overall shape, lean and ellipse
        det = R - low
        band = _rib_band(det)                         # ribs / flutes / lobes: keep their frequency band
        periodic = band is not None
        if periodic:
            det = _apply_band(det, band)
        else:
            det = 0.6 * _wrap_smooth(det, 1.2)          # random relief: calmer, smoother
        R = low + det
        if smooth:                                    # ribs stay: smooth only the shape under them
            R = _wrap_smooth(low, (0.6, smooth)) + det if periodic else _wrap_smooth(R, (0.6, smooth))
        x[0] = R
    if x.shape[0] > 4:
        x[4] = vasegen.repair_mask(x[4])
    return x
