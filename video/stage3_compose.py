"""Compose the README video (1280x720, 30 fps) from stage-1 maps and stage-2 renders, then encode MP4 + GIF.
  python video/stage3_compose.py <work_dir> <out_basename> <real_vases.jpg>
Minimal text: one stage tracker (Prompt / Diffusion / Mesh / Print) plus the prompt itself.
GIF: renders share one palette; the closing photo is a single frame with its own palette (needs gifsicle)."""
import os, sys, subprocess, shutil, numpy as np
from PIL import Image, ImageDraw, ImageFont
work, outb, real = sys.argv[1:4]
W, H, FPS = 1280, 720, 30
BG = (255, 255, 255); INK = (34, 30, 28); MUTE = (196, 190, 184); ACC = (176, 98, 52); RULE = (232, 228, 224)
FD = "/usr/share/fonts/truetype/noto/"
F = lambda n, s: ImageFont.truetype(FD + n, s)
f_prompt, f_stage = F("NotoSans-Light.ttf" if os.path.exists(FD + "NotoSans-Light.ttf") else "NotoSans-Regular.ttf", 50), F("NotoSans-Bold.ttf", 19)
T = np.load(f"{work}/traj.npz"); xs, x0s, prompt = T["xs"], T["x0s"], str(T["prompt"])
STAGES = ["Prompt", "Diffusion", "Mesh", "Print"]


def tracker(d, active):
    """Small centred stage tracker at the top: dots joined by a hairline, active stage in the accent colour."""
    ws = [d.textlength(s.upper(), font=f_stage) + 2.0 * len(s) for s in STAGES]; gap = 80
    x = (W - (sum(ws) + gap * (len(STAGES) - 1))) / 2; y = 40
    for i, (s, w) in enumerate(zip(STAGES, ws)):
        c = ACC if i == active else (INK if i < active else MUTE)
        cx = x + w / 2
        d.ellipse((cx - 5, y - 5, cx + 5, y + 5), fill=c)
        if i < len(STAGES) - 1:
            d.line((cx + 12, y, x + w + gap + ws[i + 1] / 2 - 12, y), fill=RULE, width=2)
        tx = x
        for ch in s.upper():
            d.text((tx, y + 14), ch, font=f_stage, fill=c); tx += d.textlength(ch, font=f_stage) + 2.0
        x += w + gap


def canvas(active):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); tracker(d, active); return im, d


_FEATHER = {}
def rgba(path, size):
    """Render with its shadow-catcher floor faded out towards the frame edges (no visible box on white)."""
    im = Image.open(path).convert("RGBA").resize((size, size), Image.LANCZOS)
    if size not in _FEATHER:
        u = np.linspace(-1, 1, size); X, Y = np.meshgrid(u, u)
        e = np.clip((1 - np.maximum(np.abs(X), np.abs(Y))) / 0.28, 0, 1); _FEATHER[size] = e * e * (3 - 2 * e)
    a = np.asarray(im.getchannel("A")).astype(np.float32) / 255
    sh = np.clip((a - 0.04) / 0.96, 0, 1) * _FEATHER[size]
    a = np.where(a > 0.97, a, sh)
    im.putalpha(Image.fromarray((a * 255).astype(np.uint8))); return im


def map_img(m, size):
    rgb = np.clip(m[1:4].transpose(1, 2, 0), 0, 1); r = np.clip((m[0] - 0.03) / 0.5, 0, 1)[..., None]
    a = (rgb * (0.55 + 0.45 * r))[::-1]
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    mask = Image.new("L", im.size, 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), 12, fill=255)
    out = Image.new("RGB", im.size, BG); out.paste(im, (0, 0), mask); return out


frames = []; bounds = []
def emit(im, n=1): frames.extend([im] * n)
def ease(t): return t * t * (3 - 2 * t)

# ---- scene 1: the prompt, typed
def s1(n):
    im, d = canvas(0)
    t = "“" + prompt[:n] + ("”" if n >= len(prompt) else ""); w = d.textlength("“" + prompt + "”", font=f_prompt)
    x0 = (W - w) / 2; d.text((x0, H / 2 - 30), t, font=f_prompt, fill=INK)
    if n < len(prompt):
        cx = x0 + d.textlength(t, font=f_prompt) + 5; d.rectangle((cx, H / 2 - 18, cx + 2, H / 2 + 34), fill=ACC)
    return im
for n in range(0, len(prompt) + 1): emit(s1(n), 2)
emit(s1(len(prompt)), 36)
bounds.append(len(frames))

# ---- scene 2: denoising: cylinder map (left) and the vase it predicts (right), hairline progress
MS, VS = 360, 520
def s2(s):
    im, d = canvas(1)
    im.paste(map_img(xs[s] if s < 49 else x0s[s], MS), (190, 175))
    v = rgba(f"{work}/r_steps/s{s:02d}.png", VS); im.paste(v, (660, 110), v)
    bx0, bx1, by = 190, 1090, 620
    d.line((bx0, by, bx1, by), fill=RULE, width=3)
    xe = bx0 + (bx1 - bx0) * s / 49; d.line((bx0, by, xe, by), fill=ACC, width=3)
    d.ellipse((xe - 6, by - 6, xe + 6, by + 6), fill=ACC)
    return im
for s in range(50): emit(s2(s), 3)
emit(s2(49), 24)
bounds.append(len(frames))

# ---- scene 3: noise to form, the predicted vase at six steps
SN = [0, 4, 9, 19, 34, 49]; TS = 230
def s3(k_float):
    im, d = canvas(1)
    x0, gap = 90, (W - 180 - TS) / (len(SN) - 1)
    for i, s in enumerate(SN):
        a = min(max(k_float - i, 0), 1)
        if a <= 0: continue
        a = ease(a); x = int(x0 + i * gap)
        v = rgba(f"{work}/r_steps/s{s:02d}.png", TS)
        if a < 1: v.putalpha(v.getchannel("A").point(lambda p: int(p * a)))
        im.paste(v, (x, int(250 + 30 * (1 - a))), v)
    d.line((x0 + 40, 560, W - x0 - 40, 560), fill=RULE, width=2)
    return im
for f in range(len(SN) * 8): emit(s3(f / 8))
emit(s3(len(SN)), 40)
bounds.append(len(frames))

# ---- scene 4: the watertight mesh, turntable
turn = sorted(os.listdir(f"{work}/r_turn"))
def s4(k):
    im, d = canvas(2)
    v = rgba(f"{work}/r_turn/{turn[k]}", 600); im.paste(v, ((W - 600) // 2, 95), v)
    return im
for k in range(len(turn)): emit(s4(k), 1)
bounds.append(len(frames))

# ---- scene 5: the real printed vases
rp = Image.open(real).convert("RGB"); RH = H - 130
rp = rp.resize((int(rp.width * RH / rp.height), RH), Image.LANCZOS)
if rp.width > W - 80:
    c = (rp.width - (W - 80)) // 2; rp = rp.crop((c, 0, c + W - 80, RH))
m6 = Image.new("L", rp.size, 0); ImageDraw.Draw(m6).rounded_rectangle((0, 0, rp.width - 1, rp.height - 1), 16, fill=255)
def s5():
    im, d = canvas(3); im.paste(rp, ((W - rp.width) // 2, 100), m6); return im
emit(s5(), 150)

# crossfades at scene boundaries
XF = 10; out = list(frames)
for b in bounds:
    for j in range(XF):
        a = (j + 1) / (XF + 1); k = b - XF // 2 + j
        if 0 <= k < len(out) and b + XF // 2 < len(frames):
            out[k] = Image.blend(frames[b - XF // 2 - 1], frames[b + XF // 2], a)
tmp = f"{work}/frames"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for k, f in enumerate(out): f.save(f"{tmp}/{k:04d}.png")
run = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)
run("-framerate", str(FPS), "-i", f"{tmp}/%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", outb + ".mp4")
# GIF part A: everything up to the end of the last crossfade, one shared palette
cut = bounds[-1] + XF // 2; partA = f"{work}/gifA"; shutil.rmtree(partA, ignore_errors=True); os.makedirs(partA)
for k in range(cut): os.symlink(f"{tmp}/{k:04d}.png", f"{partA}/{k:04d}.png")
vf = "fps=15,scale=760:-1:flags=lanczos"
run("-framerate", str(FPS), "-i", f"{partA}/%04d.png", "-vf", vf + ",palettegen=max_colors=160:stats_mode=diff", f"{work}/pal.png")
run("-framerate", str(FPS), "-i", f"{partA}/%04d.png", "-i", f"{work}/pal.png", "-lavfi", vf + "[x];[x][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle", f"{work}/A.gif")
# part B: the held photo as one frame with its own 256-colour palette, so it is not posterised
run("-i", f"{tmp}/{cut:04d}.png", "-vf", "scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];[b][p]paletteuse=dither=sierra2_4a", f"{work}/B.gif")
hold = (len(out) - cut) * 100 // FPS
with open(outb + ".gif", "wb") as fo:
    subprocess.run([os.environ.get("GIFSICLE", "gifsicle"), "--loopcount=forever", f"{work}/A.gif", f"-d{hold}", f"{work}/B.gif"], stdout=fo, check=True)
print(len(out), "frames", f"{len(out) / FPS:.1f}s", {e: os.path.getsize(outb + e) // 1024 for e in (".mp4", ".gif")}, "KB")
