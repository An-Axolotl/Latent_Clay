"""Render prompts.ALL x 3 seeds with the cylinder model into results/<name>/renders/<i>_s<seed>.png"""
import os, sys, numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import prompts
import generate, render, train
ALL = getattr(prompts, os.environ.get("PROMPTS", "ALL"))
if os.environ.get("CH"): train.CH = int(os.environ["CH"])   # r2 checkpoints are 8-channel

ckpt = sys.argv[1]; out = sys.argv[2]
os.makedirs(out + "/renders", exist_ok=True); os.makedirs(out + "/maps", exist_ok=True)
unet, text = generate.load(ckpt)
for seed in range(3):
    ys = train.sample(unet, text, ALL, seed=seed)
    for i, y in enumerate(ys):
        Image.fromarray(render.render(y, res=512)).save(f"{out}/renders/{i}_s{seed}.png")
        np.save(f"{out}/maps/{i}_s{seed}.npy", y.astype(np.float16))
    if seed == 0:
        render.sheet(list(ys), ALL, path=f"{out}/sheet_s0.png")
print("done")
