"""README animation: prompt -> diffusion (denoising) -> cleaned, watertight vase -> 3D print photo.
Replays the exact sample behind the printed vase (gallery50 #11, r2 checkpoint, gallery batch seed 17).
  python make_gif.py <print_photo.jpg> <out.gif>"""
import os, sys, json, textwrap, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cyl"))
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import train
train.CH = 8                                                  # r2 maps: radius, RGB, wall mask, interior RGB
import render, postproc, clean
from diffusers import DPMSolverMultistepScheduler
HERE = os.path.dirname(os.path.abspath(__file__))
photo, out = sys.argv[1], sys.argv[2]
import ast, re
src = open(f"{HERE}/cyl/gallery.py").read()
P50 = ast.literal_eval(re.search(r"PROMPTS = (\[.*?\n\])", src, re.S).group(1))
batch, idx, seed = P50[10:20], 0, 17                           # gallery50 #11 = batch 2, first item
prompt = P50[10]

dev = "cuda"
unet = train.make_unet().to(dev); unet.load_state_dict(torch.load(f"{HERE}/cyl/runs/r2/ckpt.pt", map_location=dev)["ema"]); unet.eval()
text = train.Text(dev)
sched = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", prediction_type="v_prediction")
sched.set_timesteps(50)
g = torch.Generator(device=dev).manual_seed(seed)
B = len(batch); cond = text(batch); unc = text([""] * B)
x = torch.randn(B, train.CH, 128, 128, generator=g, device=dev)
ac = sched.alphas_cumprod.to(dev)
traj = []
with torch.no_grad():
    for t in sched.timesteps:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = unet(torch.cat([x, x]), t.to(dev), encoder_hidden_states=torch.cat([cond, unc])).sample.float()
        vc, vu = v.chunk(2); vg = vu + 2.0 * (vc - vu)
        a = ac[int(t)]
        x0 = a.sqrt() * x - (1 - a).sqrt() * vg                  # v-prediction -> predicted clean map
        traj.append((train.denormalize(x[idx:idx + 1])[0].cpu().numpy(), train.denormalize(x0[idx:idx + 1])[0].cpu().numpy()))
        x = sched.step(vg, t, x).prev_sample
final = train.denormalize(x)[idx].cpu().numpy()
saved = np.load(f"{HERE}/results/gallery50/maps/11.npy").astype(np.float32)
print("replay vs saved sample, max |diff|:", float(np.abs(final - saved).max()))

W, H = 960, 540; BG = (246, 243, 238); INK = (40, 36, 32); SUB = (125, 116, 106); ACC = (176, 98, 52)
FD = "/usr/share/fonts/truetype/noto/"
f_big = ImageFont.truetype(FD + "NotoSans-Regular.ttf", 34); f_lab = ImageFont.truetype(FD + "NotoSans-Bold.ttf", 17)
f_small = ImageFont.truetype(FD + "NotoSans-Regular.ttf", 16)
STAGES = ["Prompt", "Diffusion", "Watertight mesh", "3D print"]

def base(stage, sub=""):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    x0 = 40
    for k, s in enumerate(STAGES):
        col = ACC if k == stage else SUB
        d.text((x0, 24), s, font=f_lab, fill=col); w = d.textlength(s, font=f_lab)
        if k == stage: d.line((x0, 50, x0 + w, 50), fill=ACC, width=3)
        x0 += w + 22
        if k < len(STAGES) - 1: d.text((x0 - 16, 24), "›", font=f_lab, fill=SUB)
    if sub: d.text((40, H - 36), sub, font=f_small, fill=SUB)
    return im, d

def vase_img(m, size, azim=30.0):
    a = np.asarray(render.render(m, res=size * 2, azim=azim)); msk = (a < 245).any(-1)
    im = Image.fromarray(a).resize((size, size), Image.LANCZOS)
    al = Image.fromarray((msk * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    im.putalpha(al); return im

def map_img(m, size):
    rgb = np.clip(m[1:4].transpose(1, 2, 0), 0, 1)
    r = np.clip((m[0] - 0.03) / 0.5, 0, 1)[..., None]
    shade = rgb * (0.55 + 0.45 * r)
    return Image.fromarray((shade[::-1] * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)

frames, durs = [], []
def add(im, ms): frames.append(im); durs.append(ms)

# 1. prompt typed in
for n in list(range(0, len(prompt) + 1, 2)) + [len(prompt)] * 1:
    im, d = base(0, "A text prompt is encoded with CLIP ViT-L and conditions the diffusion model.")
    t = "“" + prompt[:n] + ("│" if n < len(prompt) else "”")
    w = d.textlength(t, font=f_big); d.text(((W - w) / 2, H / 2 - 24), t, font=f_big, fill=INK)
    add(im, 60)
frames[-1:] = []; durs[-1:] = []
im, d = base(0, "A text prompt is encoded with CLIP ViT-L and conditions the diffusion model.")
t = "“" + prompt + "”"; w = d.textlength(t, font=f_big); d.text(((W - w) / 2, H / 2 - 24), t, font=f_big, fill=INK)
add(im, 1400)

# 2. denoising: left = current noisy cylinder map, right = predicted vase
steps = list(range(0, 50, 2)) + [49]
for s in steps:
    xt, x0 = traj[s]
    im, d = base(1, "Left: the 128 x 128 cylinder map being denoised (colour, shaded by radius). Right: the vase it currently predicts.")
    mp = map_img(xt if s < 49 else x0, 300); im.paste(mp, (150, 130))
    d.text((150, 100), "cylinder map (height up, angle across)", font=f_small, fill=SUB)
    v = vase_img(x0, 340); im.paste(v, (540, 110), v)
    d.text((560, 100), f"step {s + 1} / 50", font=f_small, fill=SUB)
    add(im, 140 if s < 49 else 900)

# 3. cleaned, watertight mesh, turning
clean_m = postproc.symmetrize(final)                           # the exported mesh that was printed
for k, az in enumerate(np.linspace(30, 390, 24, endpoint=False)):
    im, d = base(2, "Symmetrised and meshed: one closed, watertight body, scaled to 200 mm, exported as STL.")
    v = vase_img(clean_m, 400, azim=float(az)); im.paste(v, ((W - 400) // 2, 95), v)
    add(im, 90)

# 4. the print
ph = Image.open(photo).convert("RGB"); ph.thumbnail((W, 420), Image.LANCZOS)
for k in range(1):
    im, d = base(3, "Printed in PLA on a Bambu Lab P1S.")
    mask = Image.new("L", ph.size, 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, ph.width - 1, ph.height - 1), 18, fill=255)
    im.paste(ph, ((W - ph.width) // 2, 70), mask)
    add(im, 3200)

pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True, disposal=2)
print(out, len(frames), "frames", os.path.getsize(out) // 1024, "KB")
