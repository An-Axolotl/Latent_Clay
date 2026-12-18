"""Raymarch preview of a 4xZxT vase cylinder map (torch, GPU or CPU)."""
import math
import numpy as np
import torch
import torch.nn.functional as F

S_SCALE, SHELL_T = 0.3, 0.028   # same as vasegen (outer shell offset scale, sheet thickness)


def _lookup(x, th, z):
    """Bilinear lookup of map x (C,Z,T) at angles th and heights z (N,), periodic in theta."""
    C, Zn, Tn = x.shape
    u = (th % (2 * math.pi)) / (2 * math.pi) * Tn
    v = z.clamp(0, 1) * (Zn - 1)
    xp = torch.cat([x, x[:, :, :1]], 2)  # wrap column for interpolation
    gy = v / (Zn - 1) * 2 - 1
    # exact align_corners=True grid for Tn+1 columns: col index u -> -1 + 2u/Tn
    g = torch.stack([-1 + 2 * u / Tn, gy], -1)
    out = F.grid_sample(xp[None], g[None, None], mode="bilinear", align_corners=True)
    return out[0, :, 0]  # (C, N)


@torch.no_grad()
def render(x, res=256, elev=18.0, azim=30.0, wall=0.018, base=0.035, steps=420, device=None, bg=(1, 1, 1)):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device).clone()
    x[0] = x[0].clamp(0.03, 0.60)
    if x.shape[0] >= 10:
        x[8] = torch.minimum(x[8].clamp(0, 1), (0.60 - x[0]) / S_SCALE)  # same clamp as the mesh export (vasegen.R_MIN/R_MAX)
    rmax = float(x[0].max()) if x.shape[0] < 10 else float((x[0] + x[8] * S_SCALE * (x[9] > 0.5)).max())
    half = max(0.55, rmax * 1.15)
    el, az = math.radians(elev), math.radians(azim)
    fwd = torch.tensor([-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)], device=device)
    right = torch.tensor([-math.sin(az), math.cos(az), 0.0], device=device)
    up = torch.linalg.cross(right, fwd)
    center = torch.tensor([0, 0, 0.5], device=device)
    ext = max(half, 0.62)
    ys, xs = torch.meshgrid(torch.linspace(ext, -ext, res, device=device), torch.linspace(-ext, ext, res, device=device), indexing="ij")
    org = center + xs[..., None] * right + ys[..., None] * up - fwd * 3.0
    org = org.reshape(-1, 3); N = org.shape[0]
    ts = torch.linspace(1.5, 4.5, steps, device=device)

    def inside(p):
        rho = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
        th = torch.atan2(p[:, 1], p[:, 0]); z = p[:, 2]
        R = _lookup(x[:1], th, z)[0]
        inz = (z >= 0) & (z <= 1)
        wallok = (rho >= R - wall) & (_lookup(x[4:5], th, z)[0] > 0.5) if x.shape[0] > 4 else (rho >= R - wall)
        solid = inz & (rho <= R) & (wallok | (z <= base))
        if x.shape[0] >= 10:   # outer shell sheet at R + S where the shell mask is on
            sh = _lookup(x[8:10], th, z)
            solid = solid | (inz & (sh[1] > 0.5) & ((rho - R - sh[0] * S_SCALE).abs() <= SHELL_T / 2))
        return solid

    hit_t = torch.full((N,), float("inf"), device=device)
    prev = torch.zeros(N, dtype=torch.bool, device=device)
    for i, t in enumerate(ts):
        p = org + fwd * t
        s = inside(p)
        new = s & torch.isinf(hit_t)
        hit_t[new] = t
    hit = ~torch.isinf(hit_t)
    # refine by bisection
    dt = (ts[1] - ts[0])
    lo = hit_t - dt; hi = hit_t.clone()
    for _ in range(8):
        mid = (lo + hi) / 2
        s = inside(org + fwd * mid[:, None].nan_to_num(0, 0, 0))
        hi = torch.where(s, mid, hi); lo = torch.where(s, lo, mid)
    P = org + fwd * hi.nan_to_num(0, 0, 0)[:, None]
    # normal from implicit f = rho - R(th,z) (outer) or interior surfaces: numerical gradient of occupancy-ish field
    def field(p):
        rho = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) + 1e-9
        th = torch.atan2(p[:, 1], p[:, 0]); z = p[:, 2]
        R = _lookup(x[:1], th, z)[0]
        f_out = rho - R
        f_in = (R - wall) - rho
        f_floor = base - z
        f_bot = -z
        f_top = z - 1
        if x.shape[0] > 4:  # openwork: wall absent where mask < 0.5
            f_in = torch.maximum(f_in, (0.5 - _lookup(x[4:5], th, z)[0]) * (2.0 / x.shape[1]))
        wallf = torch.maximum(f_out, torch.minimum(f_in, f_floor))
        if x.shape[0] >= 10:
            sh = _lookup(x[8:10], th, z)
            f_sh = torch.maximum((rho - R - sh[0] * S_SCALE).abs() - SHELL_T / 2, (0.5 - sh[1]) * (2.0 / x.shape[1]))
            wallf = torch.minimum(wallf, f_sh)
        return torch.maximum(torch.maximum(wallf, f_bot), f_top)
    e = 2e-3
    n = torch.stack([field(P + torch.tensor(d, device=device) * e) - field(P - torch.tensor(d, device=device) * e)
                     for d in ([1, 0, 0], [0, 1, 0], [0, 0, 1])], -1)
    n = n / (n.norm(dim=-1, keepdim=True) + 1e-9)
    th = torch.atan2(P[:, 1], P[:, 0])
    alb = _lookup(x[1:4], th, P[:, 2]).T.clamp(0, 1)
    rho = torch.sqrt(P[:, 0] ** 2 + P[:, 1] ** 2)
    R = _lookup(x[:1], th, P[:, 2])[0]
    interior = (rho < R - wall * 0.5) & (P[:, 2] > base * 0.5)
    if x.shape[0] >= 10:   # points on the shell sheet use the outside colour
        sh = _lookup(x[8:10], th, P[:, 2])
        interior = interior & ~((sh[1] > 0.5) & ((rho - R - sh[0] * S_SCALE).abs() <= SHELL_T / 2 + 2e-3))
    if x.shape[0] >= 8:
        alb = torch.where(interior[:, None], _lookup(x[5:8], th, P[:, 2]).T.clamp(0, 1) * 0.8, alb)
    else:
        alb = torch.where(interior[:, None], alb * 0.55, alb)
    L1 = torch.tensor([0.5, -0.6, 0.7], device=device); L1 = L1 / L1.norm()
    L2 = torch.tensor([-0.7, 0.4, 0.3], device=device); L2 = L2 / L2.norm()
    diff = 0.25 + 0.65 * (n @ L1).clamp(min=0) + 0.2 * (n @ L2).clamp(min=0)
    h = (L1 - fwd); h = h / h.norm()
    spec = 0.25 * (n @ h).clamp(min=0) ** 40
    col = alb * diff[:, None] + spec[:, None]
    img = torch.tensor(bg, dtype=torch.float32, device=device).expand(N, 3).clone()
    img[hit] = col[hit]
    return (img.reshape(res, res, 3).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def sheet(maps, captions=None, res=256, cols=6, path=None):
    from PIL import Image, ImageDraw
    rows = math.ceil(len(maps) / cols)
    cap_h = 34 if captions else 0
    W = Image.new("RGB", (cols * res, rows * (res + cap_h)), "white")
    d = ImageDraw.Draw(W)
    for i, m in enumerate(maps):
        im = Image.fromarray(render(m, res=res))
        r, c = divmod(i, cols)
        W.paste(im, (c * res, r * (res + cap_h)))
        if captions:
            txt = captions[i]
            lines = [txt[:44], txt[44:88]]
            for k, ln in enumerate(lines):
                d.text((c * res + 4, r * (res + cap_h) + res + 2 + 14 * k), ln, fill=(0, 0, 0))
    if path:
        W.save(path)
    return W
