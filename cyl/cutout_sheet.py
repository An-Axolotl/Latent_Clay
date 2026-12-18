"""Sheet of Blender mesh renders: prompt | before | after.  python cutout_sheet.py <cutouts dir> <out.png> [cols]"""
import sys, json, os
from PIL import Image, ImageDraw, ImageFont
d, outp = sys.argv[1], sys.argv[2]; cols = int(sys.argv[3]) if len(sys.argv) > 3 else 2
rows = json.load(open(f"{d}/check.json")); S = 360; LW = 230
try: font = ImageFont.truetype("DejaVuSans.ttf", 17)
except OSError: font = ImageFont.load_default()
nr = (len(rows) + cols - 1) // cols
W = Image.new("RGB", (cols * (LW + 2 * S), 40 + nr * S), "white"); dr = ImageDraw.Draw(W)
for c in range(cols):
    dr.text((c * (LW + 2 * S) + LW + 10, 10), "before (model's hole map)", fill="black", font=font)
    dr.text((c * (LW + 2 * S) + LW + S + 10, 10), "after (programmed cut-outs)", fill="black", font=font)
for k, r in enumerate(rows):
    rr, cc = divmod(k, cols); x0 = cc * (LW + 2 * S); y0 = 40 + rr * S
    words, line, lines = r["prompt"].split(), "", []
    for w in words:
        if len(line + w) > 22: lines.append(line); line = ""
        line += w + " "
    lines.append(line)
    dr.text((x0 + 8, y0 + S // 2 - 11 * len(lines)), f"#{r['i']}\n" + "\n".join(lines), fill="black", font=font)
    for j, tag in enumerate(["before", "after"]):
        im = Image.open(f"{d}/shots/{r['i']:02d}_{tag}.png").convert("RGBA").resize((S, S))
        bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im)
        W.paste(bg.convert("RGB"), (x0 + LW + j * S, y0))
W.save(outp); print(outp)
