"""50 new vases from fresh prompts in one numbered image, to pick from.
  python gallery.py --out ../results/gallery50
Saves each map as maps/<n>.npy so a pick can be exported later with:
  python export_pick.py ../results/gallery50 <n>"""
import argparse, os, json, textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import train, render, vasegen, postproc, cutouts, clean
from generate import load

PROMPTS = [
    # classic ceramics
    "sage green wheel-thrown teardrop vase with a long neck",
    "white matte bud vase with a rolled lip",
    "terracotta amphora vase with fine horizontal ridges",
    "black glossy ginger jar vase",
    "cream speckled stoneware moon vase",
    "blue and white striped cylinder vase",
    "ochre mottled glaze pear vase",
    "pale pink blush glazed ovoid vase with a short neck",
    "charcoal crackle glaze barrel vase",
    "cobalt blue drip glaze bottle vase",
    "ivory and gold lustre teardrop vase",
    "rust red flame glaze tall bottle vase",
    "oatmeal stoneware squat round vase with a wide mouth",
    "celadon ribbed gourd vase",
    "terracotta urn vase with a flared rim",
    # stone / sculptural
    "white marble carved flat pebble vase",
    "travertine heavy bottomed bottle vase",
    "black granite hourglass vase",
    "grey stone hammered tapered vase",
    "green marble bulbous vase",
    # spirals / ribs / facets
    "white soft spiral teardrop vase",
    "orange ribbed bud vase",
    "lilac twisted faceted tall vase",
    "teal low-poly faceted bottle vase",
    "white spiky star vase with a twist",
    "copper metallic wavy surface tall vase",
    "mint green spiral ribbed orb vase",
    "black fluted cylinder vase",
    # 3D printed / openwork
    "white 3D printed organic lattice vase",
    "black diamond lattice teardrop vase",
    "orange criss-cross lattice bottle vase",
    "white voronoi openwork orb vase",
    "grey square grid lattice tall vase",
    "white bell vase with round holes",
    "blue spiral slotted vase",
    "white lattice tulip vase with a petal rim",
    "sand coloured perforated cone vase with diamond holes",
    "pink large-cell lattice ovoid vase",
    "green vertical slatted cylinder vase",
    "white bubble perforated sphere vase",
    # rims / folds / odd shapes
    "white folded calla lily vase",
    "yellow scalloped rim tulip vase",
    "lilac leaning organic vase with a slanted opening",
    "green stacked cone vase",
    "red wavy rim bowl-shaped vase",
    "blush pink petal rim bell vase",
    "black and white ombre stacked geometric vase",
    "coral 3D printed tulip vase with a wavy rim",
    "grey cylinder vase with a mustard interior",
    "navy raku crackle round squat vase",
]
assert len(PROMPTS) == 50

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results/gallery50")
ap.add_argument("--ckpt", default=os.path.join(os.path.dirname(__file__), "runs/r3/ckpt.pt"))
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--prompts", help="JSON list of prompts (default: the 50 above)")
ap.add_argument("--cols", type=int, default=10)
ap.add_argument("--rebuild", action="store_true", help="re-render saved maps (no sampling)")
ap.add_argument("--no_sym", dest="sym", action="store_false", help="skip the symmetry/smoothing clean-up")
a = ap.parse_args()
if a.prompts: PROMPTS = json.load(open(a.prompts))
N = len(PROMPTS)
os.makedirs(f"{a.out}/maps", exist_ok=True); os.makedirs(f"{a.out}/renders", exist_ok=True)
if a.rebuild:
    ys = [np.load(f"{a.out}/maps/{n:02d}.npy").astype(np.float32) for n in range(1, N + 1)]
else:
    unet, text = load(a.ckpt)
    ys = []
    for b in range(0, N, 10):
        ys += list(train.sample(unet, text, PROMPTS[b:b + 10], seed=a.seed + b))
ims = []
for n, (p, y) in enumerate(zip(PROMPTS, ys), 1):
    y = np.asarray(y, np.float32).copy()
    if not a.rebuild:
        np.save(f"{a.out}/maps/{n:02d}.npy", y.astype(np.float16))   # raw sample; export_pick cleans it the same way
    if a.sym:
        y = postproc.symmetrize(y)
        y, _ = clean.clean(y, p, seed=n)              # solid / function-drawn holes, no handles, smoothed
    elif y.shape[0] > 4:
        y[4] = vasegen.repair_mask(y[4])
    im = render.render(y, res=384); Image.fromarray(im).save(f"{a.out}/renders/{n:02d}.png"); ims.append(im)
json.dump({f"{n:02d}": p for n, p in enumerate(PROMPTS, 1)}, open(f"{a.out}/prompts.json", "w"), indent=1)

# numbered grid, prompt under each vase
S, CAP, COLS, PAD = 260, 58, a.cols, 10
rows = (N + COLS - 1) // COLS
try:
    F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    FB = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
except OSError:
    F = FB = ImageFont.load_default()
W, H = COLS * S + 2 * PAD, rows * (S + CAP) + 2 * PAD
sheet = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(sheet)


def tight(im):
    m = (im < 245).any(-1)
    if not m.any(): return Image.fromarray(im)
    ys_, xs = np.where(m); h = max(np.ptp(ys_), np.ptp(xs)) + 24; cy, cx = (ys_.min() + ys_.max()) // 2, (xs.min() + xs.max()) // 2
    big = np.full((im.shape[0] + 2 * h, im.shape[1] + 2 * h, 3), 255, np.uint8); big[h:h + im.shape[0], h:h + im.shape[1]] = im
    return Image.fromarray(big[cy + h - h // 2: cy + h - h // 2 + h, cx + h - h // 2: cx + h - h // 2 + h])


for k, (p, im) in enumerate(zip(PROMPTS, ims)):
    r, c = divmod(k, COLS); x0, y0 = PAD + c * S, PAD + r * (S + CAP)
    sheet.paste(tight(im).resize((S - 20, S - 20)), (x0 + 10, y0))
    d.text((x0 + 8, y0 + S - 16), f"{k + 1}", font=FB, fill=(180, 60, 30))
    for j, ln in enumerate(textwrap.wrap(p, 34)[:3]):
        d.text((x0 + 8, y0 + S + 6 + 16 * j), ln, font=F, fill=(20, 20, 20))
sheet.save(f"{a.out}/gallery.png"); print(f"{a.out}/gallery.png", sheet.size)
