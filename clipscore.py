"""CLIP ViT-L/14 image-text similarity of each render to its prompt, and prompt-retrieval accuracy
(is the render closest to its own prompt among all 27?). Usage: python clipscore.py results_dir [results_dir ...]"""
import sys, glob, os, re, torch, numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import prompts
from prompts import REFS
ALL = getattr(prompts, os.environ.get("PROMPTS", "ALL"))
m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").cuda().eval().half()
pr = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
with torch.no_grad():
    T = m.text_projection(m.text_model(**pr(text=["a photo of a " + p for p in ALL], return_tensors="pt", padding=True).to("cuda")).pooler_output)
    T = T / T.norm(dim=-1, keepdim=True)
for d in sys.argv[1:]:
    fs = sorted(glob.glob(os.path.join(d, "renders", "*_s" + os.environ.get("SEEDS", "*") + ".png")))
    sims, top1, refsim = [], [], []
    for f in fs:
        i = int(re.match(r"(\d+)_s", os.path.basename(f)).group(1))
        with torch.no_grad():
            px = pr(images=Image.open(f).convert("RGB"), return_tensors="pt")["pixel_values"].cuda().half()
            I = m.visual_projection(m.vision_model(pixel_values=px).pooler_output)
        I = I / I.norm(dim=-1, keepdim=True)
        s = (I @ T.T)[0].float().cpu().numpy()
        sims.append(s[i]); top1.append(int(s.argmax() == i))
        if i < len(REFS): refsim.append(s[i])
    print(f"{d}: n={len(fs)}  CLIP sim {np.mean(sims)*100:.2f}  top1 retrieval {np.mean(top1)*100:.1f}%  refs sim {np.mean(refsim)*100:.2f}")
