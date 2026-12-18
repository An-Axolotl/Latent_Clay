"""Styled figure: prompt above, vase below, 2 x 5 cards. First card = the 3D-printed vase (gallery50 #11)."""
import os, sys, json, textwrap, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cyl"))
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import render, postproc, clean
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
g50 = json.load(open(f"{R}/gallery50/prompts.json")); g100 = json.load(open(f"{R}/gallery100/prompts.json"))
items = [(f"{R}/gallery50/maps/11.npy", g50["11"], 11, True)] + \
        [(f"{R}/gallery100/maps/{n:02d}.npy", g100[f"{n:02d}"], n, False) for n in [53, 51, 63, 10, 70, 75, 43, 12, 9]]
FONT = "/usr/share/fonts/truetype/noto/"
def font(name, size, fallback="/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"):
    for p in [FONT + name, fallback]:
        if os.path.exists(p): return ImageFont.truetype(p, size)
    return ImageFont.load_default()
SC = 2                                                       # supersample
F_PROMPT = font("NotoSans-Regular.ttf", 23 * SC); F_TAG = font("NotoSans-Medium.ttf", 15 * SC, "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
COLS, CW, CH, GAP, M = 5, 360 * SC, 560 * SC, 28 * SC, 48 * SC
BG, CARD, INK, SUB, ACC = (246, 243, 238), (255, 255, 255), (40, 36, 32), (120, 112, 104), (176, 98, 52)

def vase(path, prompt, seed):
    x = postproc.symmetrize(np.load(path).astype(np.float32))
    x, hires = clean.clean(x, prompt, seed=seed)
    if hires is not None and "M" in hires:          # cut-outs / rim: draw from the fine mask the mesher uses
        import cutouts
        rf = hires["M"].shape[0] // x.shape[1]
        x = np.stack([hires["M"] if c == 4 else cutouts._up(x[c], rf) for c in range(x.shape[0])]).astype(np.float32)
    im = render.render(x, res=720)
    a = np.asarray(im)
    m = (a < 245).any(-1); ys, xs = np.where(m)
    im = Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    alpha = Image.fromarray((m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    im.putalpha(alpha); return im

rows = (len(items) + COLS - 1) // COLS
W, H = 2 * M + COLS * CW + (COLS - 1) * GAP, 2 * M + rows * CH + (rows - 1) * GAP
fig = Image.new("RGB", (W, H), BG)
shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0)); sd = ImageDraw.Draw(shadow)
for k in range(len(items)):
    r, c = divmod(k, COLS); x0, y0 = M + c * (CW + GAP), M + r * (CH + GAP)
    sd.rounded_rectangle((x0, y0 + 6 * SC, x0 + CW, y0 + CH + 6 * SC), 22 * SC, fill=(60, 40, 20, 38))
fig.paste(shadow.filter(ImageFilter.GaussianBlur(10 * SC)), (0, 0), shadow.filter(ImageFilter.GaussianBlur(10 * SC)))
d = ImageDraw.Draw(fig)
for k, (path, prompt, seed, printed) in enumerate(items):
    r, c = divmod(k, COLS); x0, y0 = M + c * (CW + GAP), M + r * (CH + GAP)
    d.rounded_rectangle((x0, y0, x0 + CW, y0 + CH), 22 * SC, fill=CARD)
    # prompt, centred, above the vase
    lines = textwrap.wrap(prompt[:1].upper() + prompt[1:], 26); ty = y0 + 30 * SC
    for ln in lines:
        w = d.textlength(ln, font=F_PROMPT); d.text((x0 + (CW - w) / 2, ty), ln, font=F_PROMPT, fill=INK); ty += 34 * SC
    if False and printed:                      # tag removed
        t = "3D PRINTED"; w = d.textlength(t, font=F_TAG); px, py = x0 + (CW - w) / 2, ty + 8 * SC
        d.rounded_rectangle((px - 12 * SC, py - 5 * SC, px + w + 12 * SC, py + 22 * SC), 14 * SC, outline=ACC, width=2 * SC)
        d.text((px, py - 1 * SC), t, font=F_TAG, fill=ACC)
    top = y0 + 30 * SC + 3 * 34 * SC + 44 * SC; bot = y0 + CH - 26 * SC
    v = vase(path, prompt, seed); bw, bh = CW - 70 * SC, bot - top
    s = min(bw / v.width, bh / v.height); v = v.resize((int(v.width * s), int(v.height * s)), Image.LANCZOS)
    vx, vy = x0 + (CW - v.width) // 2, bot - v.height
    # soft contact shadow
    el = Image.new("L", (W, H), 0); ImageDraw.Draw(el).ellipse((vx + v.width * 0.18, bot - 7 * SC, vx + v.width * 0.82, bot + 7 * SC), fill=70)
    el = el.filter(ImageFilter.GaussianBlur(7 * SC)); fig.paste((120, 110, 100), (0, 0), el)
    fig.paste(v, (vx, vy), v)
    d = ImageDraw.Draw(fig)
out = sys.argv[1] if len(sys.argv) > 1 else f"{R}/compare/figure_printed_plus9.png"
fig.resize((W // SC, H // SC), Image.LANCZOS).save(out); fig.save(out.replace(".png", "_2x.png")); print(out, (W // SC, H // SC))
