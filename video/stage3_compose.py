"""Compose the README video (1280x720, 30 fps) from stage-1 maps and stage-2 renders, then encode MP4 + GIF.
  python video/stage3_compose.py <work_dir> <print_photo.jpg> <out_basename> [real_vases.jpg]"""
import os, sys, subprocess, shutil, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
work, photo, outb = sys.argv[1:4]; real = sys.argv[4] if len(sys.argv) > 4 else None
W, H, FPS = 1280, 720, 30
BG = (255, 255, 255); INK = (28, 28, 30); SUB = (120, 120, 124); RULE = (214, 214, 218)
FD = "/usr/share/fonts/truetype/noto/"
F = lambda n, s: ImageFont.truetype(FD + n, s)
f_prompt, f_lab, f_cap, f_step = F("NotoSans-Regular.ttf", 44), F("NotoSans-Bold.ttf", 17), F("NotoSans-Regular.ttf", 17), F("NotoSans-Bold.ttf", 18)
T = np.load(f"{work}/traj.npz"); xs, x0s, prompt = T["xs"], T["x0s"], str(T["prompt"])
STOPS = [(214, 69, 65), (236, 138, 45), (232, 196, 44), (122, 186, 72), (46, 160, 90)]   # red -> green, as in step timelines
def grad(u):
    u = min(max(u, 0), 1) * (len(STOPS) - 1); i = min(int(u), len(STOPS) - 2); t = u - i
    return tuple(int(a + (b - a) * t) for a, b in zip(STOPS[i], STOPS[i + 1]))

def label(d, xy, text, fill=SUB, font=None, spacing=2.2):
    x, y = xy; font = font or f_lab
    for ch in text.upper():
        d.text((x, y), ch, font=font, fill=fill); x += d.textlength(ch, font=font) + spacing
    return x

_FEATHER = {}
def rgba(path, size):
    """Render with its shadow-catcher floor faded out towards the frame edges (no visible box on white)."""
    im = Image.open(path).convert("RGBA").resize((size, size), Image.LANCZOS)
    if size not in _FEATHER:
        u = np.linspace(-1, 1, size); X, Y = np.meshgrid(u, u)
        e = np.clip((1 - np.maximum(np.abs(X), np.abs(Y))) / 0.28, 0, 1); _FEATHER[size] = e * e * (3 - 2 * e)
    a = np.asarray(im.getchannel("A")).astype(np.float32) / 255
    sh = np.clip((a - 0.04) / 0.96, 0, 1) * _FEATHER[size]          # floor shadow: fade towards the edges
    a = np.where(a > 0.97, a, sh)                                  # vase pixels stay opaque
    im.putalpha(Image.fromarray((a * 255).astype(np.uint8))); return im

def on_bg(im, size=None):
    c = Image.new("RGB", (W, H), BG); return c

def map_img(m, size):
    rgb = np.clip(m[1:4].transpose(1, 2, 0), 0, 1); r = np.clip((m[0] - 0.03) / 0.5, 0, 1)[..., None]
    a = (rgb * (0.55 + 0.45 * r))[::-1]
    return Image.fromarray((a * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)

frames = []; bounds = []
def emit(im, n=1): frames.extend([im] * n)
def ease(t): return t * t * (3 - 2 * t)

# ---- scene 1: prompt
def s1(n):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    label(d, (64, 56), "Text prompt")
    t = "“" + prompt[:n] + ("”" if n >= len(prompt) else ""); w = d.textlength("“" + prompt + "”", font=f_prompt)
    x0 = (W - w) / 2; d.text((x0, H / 2 - 34), t, font=f_prompt, fill=INK)
    if n < len(prompt):
        cx = x0 + d.textlength(t, font=f_prompt) + 4; d.rectangle((cx, H / 2 - 26, cx + 2, H / 2 + 22), fill=INK)
    d.text((64, H - 70), "encoded by a frozen CLIP ViT-L/14 text encoder", font=f_cap, fill=SUB)
    return im
for n in range(0, len(prompt) + 1): emit(s1(n), 2)
emit(s1(len(prompt)), 30)
bounds.append(len(frames))

# ---- scene 2: denoising, map on the left, predicted vase on the right, progress bar below
MS, VS = 380, 500
def s2(s):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    label(d, (64, 56), "Diffusion")
    d.text((64 + 160, 54), f"step {s + 1} / 50", font=f_cap, fill=SUB)
    mx, my = 170, 150
    im.paste(map_img(xs[s] if s < 49 else x0s[s], MS), (mx, my))
    label(d, (mx, my + MS + 16), "Cylinder map", font=f_cap, spacing=1.6)
    v = rgba(f"{work}/r_steps/s{s:02d}.png", VS); im.paste(v, (690, 95), v)
    label(d, (690 + VS // 2 - 70, my + MS + 16), "Predicted vase", font=f_cap, spacing=1.6)
    # gradient progress bar
    bx0, bx1, by = 170, 1110, 640
    d.rounded_rectangle((bx0, by, bx1, by + 8), 4, fill=RULE)
    u = s / 49; xe = bx0 + (bx1 - bx0) * u
    for x in range(bx0, int(xe) + 1, 2): d.line((x, by, x, by + 8), fill=grad((x - bx0) / (bx1 - bx0)), width=2)
    d.ellipse((xe - 9, by - 5, xe + 9, by + 13), fill=grad(u), outline=(255, 255, 255), width=3)
    d.text((bx0, by + 16), "noise", font=f_cap, fill=SUB); w = d.textlength("vase", font=f_cap); d.text((bx1 - w, by + 16), "vase", font=f_cap, fill=SUB)
    return im
for s in range(50): emit(s2(s), 3)
emit(s2(49), 24)
bounds.append(len(frames))

# ---- scene 3: timeline of predictions, coloured like an iteration timeline
SN = [0, 4, 9, 19, 34, 49]; TS = 230
def s3(k_float):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    label(d, (64, 56), "From noise to form")
    x0, gap, ay = 90, (W - 180 - TS) / (len(SN) - 1), 560
    d.line((x0 + 20, ay, W - 110, ay), fill=RULE, width=3)
    d.polygon([(W - 110, ay - 7), (W - 96, ay), (W - 110, ay + 7)], fill=RULE)
    for i, s in enumerate(SN):
        a = min(max(k_float - i, 0), 1)
        if a <= 0: continue
        a = ease(a); x = int(x0 + i * gap)
        v = rgba(f"{work}/r_steps/s{s:02d}.png", TS)
        if a < 1: v.putalpha(v.getchannel("A").point(lambda p: int(p * a)))
        im.paste(v, (x, int(250 + 30 * (1 - a))), v)
        c = grad(s / 49); cx = x + TS // 2
        d.line((cx, ay - 12, cx, ay + 12), fill=c, width=3)
        t = f"Step {s + 1}"; w = d.textlength(t, font=f_step); d.text((cx - w / 2, ay + 20), t, font=f_step, fill=c)
    return im
for f in range(len(SN) * 8): emit(s3(f / 8))
emit(s3(len(SN)), 45)
bounds.append(len(frames))

# ---- scene 4: watertight mesh turntable
turn = sorted(os.listdir(f"{work}/r_turn"))
def s4(k):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    label(d, (64, 56), "Watertight mesh")
    v = rgba(f"{work}/r_turn/{turn[k]}", 600); im.paste(v, ((W - 600) // 2, 80), v)
    d.text((64, H - 70), "one closed body · scaled to 200 mm · exported as STL", font=f_cap, fill=SUB)
    return im
for k in range(len(turn)): emit(s4(k), 1)
bounds.append(len(frames))

# ---- scene 5: design next to the print, slow push-in
ph = Image.open(photo).convert("RGB")
PH = 520; ph = ph.resize((int(ph.width * PH / ph.height), PH), Image.LANCZOS)
def s5(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    label(d, (64, 56), "Design")
    xr = W // 2 + 40; label(d, (xr, 56), "3D print")
    v = rgba(f"{work}/r_turn/{turn[0]}", 560); im.paste(v, (W // 4 - 280 + 20, 95), v)
    z = 1 + 0.05 * t; pw, phh = int(ph.width * z), int(ph.height * z)
    p = ph.resize((pw, phh), Image.LANCZOS).crop(((pw - ph.width) // 2, (phh - ph.height) // 2, (pw - ph.width) // 2 + ph.width, (phh - ph.height) // 2 + ph.height))
    m = Image.new("L", p.size, 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, p.width - 1, p.height - 1), 14, fill=255)
    im.paste(p, (xr + (W - xr - 64 - p.width) // 2, 110), m)
    d.text((64, H - 70), "printed in PLA on a Bambu Lab P1S, no repair needed", font=f_cap, fill=SUB)
    return im
N5 = 110
for k in range(N5): emit(s5(k / N5))

# ---- scene 6 (optional): photo of real printed vases, full frame
if real:
    bounds.append(len(frames))
    rp = Image.open(real).convert("RGB"); RH = H - 170
    rp = rp.resize((int(rp.width * RH / rp.height), RH), Image.LANCZOS)   # whole photo, no crop
    m6 = Image.new("L", rp.size, 0); ImageDraw.Draw(m6).rounded_rectangle((0, 0, rp.width - 1, rp.height - 1), 14, fill=255)
    def s6(t):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
        x0 = (W - rp.width) // 2; label(d, (x0, 52), "Real vases")
        im.paste(rp, (x0, 88), m6)
        d.text((x0, 88 + RH + 16), "real vases made from prompt2diffusion-ceramics", font=f_cap, fill=SUB)
        return im
    emit(s6(0), 150)   # held still: a push-in on a photo bloats the GIF ~3x

# crossfades at scene boundaries
XF = 10; out = list(frames)
for b in bounds:
    for j in range(XF):
        a = (j + 1) / (XF + 1); k = b - XF // 2 + j
        if 0 <= k < len(out): out[k] = Image.blend(frames[b - XF // 2 - 1], frames[b + XF // 2], a) if b + XF // 2 < len(frames) else out[k]
tmp = f"{work}/frames"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for k, f in enumerate(out): f.save(f"{tmp}/{k:04d}.png")
run = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)
run("-framerate", str(FPS), "-i", f"{tmp}/%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", outb + ".mp4")
vf = "fps=15,scale=800:-1:flags=lanczos"
run("-i", outb + ".mp4", "-vf", vf + ",palettegen=max_colors=128:stats_mode=diff", f"{work}/pal.png")
run("-i", outb + ".mp4", "-i", f"{work}/pal.png", "-lavfi", vf + "[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", outb + ".gif")
print(len(out), "frames", f"{len(out) / FPS:.1f}s", {e: os.path.getsize(outb + e) // 1024 for e in (".mp4", ".gif")}, "KB")
