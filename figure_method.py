"""Method figure for the README: assets/method.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BG, INK, SUB = "#f6f3ee", "#282420", "#786f68"
FILL = ["#e9d8c8", "#dfc0a3", "#c98f62", "#b06234", "#8a4723", "#5e3018"]
STEPS = [("Prompt", "“sage green\nteardrop vase”"), ("CLIP", "ViT-L/14\ntext embedding"),
         ("Diffusion", "126M UNet\ncylinder map"), ("Clean-up", "symmetry, ribs,\ncut-outs"),
         ("Mesh", "watertight,\nprint-ready"), ("Print", "STL / GLB\n~1 s per vase")]

fig, ax = plt.subplots(figsize=(13, 2.6), facecolor=BG)
ax.set_facecolor(BG); ax.set_xlim(0, 13); ax.set_ylim(0, 2.6); ax.set_axis_off()
w, g = 1.85, 0.36
for i, ((t, s), c) in enumerate(zip(STEPS, FILL)):
    x = 0.06 + i * (w + g)
    ax.add_patch(FancyBboxPatch((x, 0.35), w, 1.9, boxstyle="round,pad=0.02,rounding_size=0.16", fc=c, ec="none"))
    tc = INK if i < 2 else "white"
    ax.text(x + w / 2, 1.72, t, ha="center", va="center", fontsize=14, color=tc, fontweight="bold")
    ax.text(x + w / 2, 0.98, s, ha="center", va="center", fontsize=9.5, color=tc, linespacing=1.4)
    if i:
        ax.add_patch(FancyArrowPatch((x - g + 0.05, 1.3), (x - 0.05, 1.3), arrowstyle="-|>", mutation_scale=15, color=SUB, lw=1.6))
fig.savefig("assets/method.png", dpi=160, bbox_inches="tight", facecolor=BG)
