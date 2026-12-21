"""Method figure for the README with a real example of every stage -> assets/method.png
  python figure_method.py [work_dir]     (work_dir from video/stage1_replay.py; default gen/vwork)
Follows the printed vase (traj.npz) from prompt to print; the clean-up panel uses a cut-out prompt so the code-drawn
holes are visible. Needs the r3 weights in cyl/runs/r3/ckpt.pt."""
import os, sys, numpy as np, torch, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']})
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "cyl"))
import train, postproc, clean, render, cutouts

work = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gen/vwork")
BG, INK, SUB, ACC, CARD = "#ffffff", "#282420", "#857a71", "#b06234", "#f6f1ea"
CUT_PROMPT, CUT_SEED = "white sphere orb with horizontal slices", 0
T = np.load(f"{work}/traj.npz"); xs, x0s, prompt = T["xs"], T["x0s"], str(T["prompt"])
dev = "cuda"


def map_img(m):
    rgb = np.clip(m[1:4].transpose(1, 2, 0), 0, 1); r = np.clip((m[0] - 0.03) / 0.5, 0, 1)[..., None]
    return (rgb * (0.55 + 0.45 * r))[::-1]


def crop_render(x, res=640):
    a = np.asarray(render.render(x, res=res)); m = (a < 245).any(-1); ys, xs_ = np.where(m)
    p = 12; return a[max(ys.min() - p, 0):ys.max() + p, max(xs_.min() - p, 0):xs_.max() + p]


def cleaned(x, prompt, seed):
    x, hires = clean.clean(x, prompt, seed=seed)
    if hires is not None and "M" in hires:                       # draw cut-outs from the fine mask the mesher uses
        rf = hires["M"].shape[0] // x.shape[1]
        x = np.stack([hires["M"] if c == 4 else cutouts._up(x[c], rf) for c in range(x.shape[0])]).astype(np.float32)
    return x


# ---- data for each panel
text = train.Text(dev)
emb = text([prompt])[0].cpu().numpy()                            # (77, 768) CLIP token embeddings
ntok = len(text.tok(prompt).input_ids)
unet = train.make_unet().to(dev); unet.load_state_dict(torch.load(f"{HERE}/cyl/runs/r3/ckpt.pt", map_location=dev)["ema"]); unet.eval()
raw = train.sample(unet, text, [CUT_PROMPT], seed=CUT_SEED)[0]
before = crop_render(postproc.symmetrize(raw))
after = crop_render(cleaned(postproc.symmetrize(raw), CUT_PROMPT, CUT_SEED * 100))
mesh = trimesh.load(f"{work}/final.ply")
photo = np.asarray(Image.open(f"{HERE}/assets/printed_vase.jpg").convert("RGB"))

# ---- figure
fig = plt.figure(figsize=(16, 3.9), facecolor=BG)
N, L, R, GAP, Y, Hh = 6, 0.01, 0.99, 0.03, 0.16, 0.66
w = (R - L - GAP * (N - 1)) / N
TITLES = [("Prompt", "plain text"), ("CLIP", "token embedding"), ("Diffusion", "noise → cylinder map"),
          ("Clean-up", "symmetry, cut-outs"), ("Mesh", "watertight"), ("Print", "STL → printer")]


def panel(i, three_d=False):
    x = L + i * (w + GAP)
    ax = fig.add_axes([x, Y, w, Hh], projection="3d" if three_d else None)
    if not three_d:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
    t, s = TITLES[i]
    fig.text(x + w / 2, Y + Hh + 0.1, t, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    fig.text(x + w / 2, Y - 0.07, s, ha="center", va="center", fontsize=10.5, color=SUB)
    if i:
        fig.add_artist(FancyArrowPatch((x - GAP + 0.004, Y + Hh / 2), (x - 0.004, Y + Hh / 2), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=15, color="#b9b0a8", lw=1.6))
    return ax


# 1 prompt card
ax = panel(0); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.add_patch(FancyBboxPatch((0.04, 0.2), 0.92, 0.6, boxstyle="round,pad=0.02,rounding_size=0.06", fc=CARD, ec="none"))
words = prompt.split(); mid = (len(words) + 1) // 2
ax.text(0.5, 0.5, "“" + " ".join(words[:mid]) + "\n" + " ".join(words[mid:]) + "”", ha="center", va="center",
        fontsize=12.5, color=INK, linespacing=1.5, style="italic")

# 2 CLIP embedding heat map: one row per token, first 96 dimensions
ax = panel(1)
e = emb[:ntok, :96]; e = (e - e.mean()) / e.std()
cm = matplotlib.colors.LinearSegmentedColormap.from_list("clay", ["#3e5c76", "#f6f1ea", ACC])
ax.imshow(e, cmap=cm, vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest", extent=(0, 96, ntok - 0.5, -0.5))
ax.set_xlim(-42, 96)
toks = ["[start]"] + [t.replace("</w>", "") for t in text.tok.convert_ids_to_tokens(text.tok(prompt).input_ids)[1:ntok + 1]]
for k, t in enumerate(toks[:ntok]):
    ax.text(-3, k, t.replace("<|endoftext|>", "[end]"), ha="right", va="center", fontsize=8.5, color=SUB)

# 3 diffusion: a fanned deck from noise to the final map
ax = panel(2); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("auto")
for k, (s, off) in enumerate([(0, 0.0), (22, 0.17), (49, 0.34)]):
    m = map_img(xs[s] if s < 49 else x0s[s])
    ax.imshow(m, extent=(0.02 + off, 0.62 + off, 0.36 - off * 0.9, 0.96 - off * 0.9), zorder=k)
    ax.add_patch(FancyBboxPatch((0.02 + off, 0.36 - off * 0.9), 0.6, 0.6, boxstyle="square,pad=0", fc="none", ec="white", lw=2, zorder=k + 0.5))

# 4 clean-up: raw sample -> code-drawn cut-outs
ax = panel(3)
hh = max(before.shape[0], after.shape[0])
pad = lambda a: np.pad(a, ((hh - a.shape[0], 0), (0, 0), (0, 0)), constant_values=255)
gap_ = np.full((hh, 24, 3), 255, np.uint8)
ax.imshow(np.concatenate([pad(before), gap_, pad(after)], 1))
ax.annotate("", xy=(0.56, 0.5), xytext=(0.44, 0.5), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color=ACC, lw=1.4))

# 5 mesh: the outer surface of the printed mesh, resampled onto a coarse height x angle grid so the faces read clearly
ax = panel(4, three_d=True); ax.set_axis_off(); ax.set_facecolor(BG)
v = mesh.vertices - mesh.vertices.mean(0); up = int(np.argmax(np.ptp(v, 0))); h1, h2 = [k for k in range(3) if k != up]
z, rr, th = v[:, up], np.hypot(v[:, h1], v[:, h2]), np.arctan2(v[:, h2], v[:, h1])
NZ, NT = 34, 40
zi = np.clip(((z - z.min()) / np.ptp(z) * NZ).astype(int), 0, NZ - 1); ti = ((th + np.pi) / (2 * np.pi) * NT).astype(int) % NT
R_ = np.zeros((NZ, NT)); np.maximum.at(R_, (zi, ti), rr)
for k in range(NZ):                                              # fill empty bins from their row
    row = R_[k]; row[row == 0] = row[row > 0].max() if (row > 0).any() else 0
zc = np.linspace(z.min(), z.max(), NZ); tc = np.linspace(-np.pi, np.pi, NT + 1)
Rg = np.concatenate([R_, R_[:, :1]], 1); Tg, Zg = np.meshgrid(tc, zc)
Xs, Ys = Rg * np.cos(Tg), Rg * np.sin(Tg)
ls = matplotlib.colors.LightSource(azdeg=225, altdeg=35)
ax.plot_surface(Xs, Ys, Zg, color="#efe7da", edgecolor="#b97a55", linewidth=0.25, shade=True, lightsource=ls, antialiased=True)
r = max(np.abs(Xs).max(), np.abs(Zg).max()) * 0.62
ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r); ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=14, azim=-60)

# 6 the print (whole photo, true aspect)
ax = panel(5); ax.imshow(photo); ax.set_aspect("equal")

fig.savefig(f"{HERE}/assets/method.png", dpi=150, facecolor=BG)
print("method done")
