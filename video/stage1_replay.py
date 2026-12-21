"""Replay the printed sample (gallery50 #11, r2 checkpoint, batch seed 17) and save, per denoising step,
the noisy map, the predicted clean map and a mesh of the predicted vase; plus the final printed mesh.
  python video/stage1_replay.py <work_dir>
r2 weights: mkdir -p cyl/runs/r2 && gh release download v1.0 -R An-Axolotl/prompt-2-diffusion-ceramics-generation -p vase_r2_ema.pt -O cyl/runs/r2/ckpt.pt"""
import os, sys, ast, re, numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "cyl"))
import train
train.CH = 8                                                   # r2 maps: radius, RGB, wall mask, interior RGB
import postproc, vasegen
from diffusers import DPMSolverMultistepScheduler
out = sys.argv[1]; os.makedirs(f"{out}/steps", exist_ok=True)
src = open(f"{HERE}/cyl/gallery.py").read()
P50 = ast.literal_eval(re.search(r"PROMPTS = (\[.*?\n\])", src, re.S).group(1))
batch, idx, seed = P50[10:20], 0, 17
dev = "cuda"
unet = train.make_unet().to(dev); unet.load_state_dict(torch.load(f"{HERE}/cyl/runs/r2/ckpt.pt", map_location=dev)["ema"]); unet.eval()
text = train.Text(dev)
sched = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", prediction_type="v_prediction")
sched.set_timesteps(50)
g = torch.Generator(device=dev).manual_seed(seed)
B = len(batch); cond = text(batch); unc = text([""] * B)
x = torch.randn(B, train.CH, 128, 128, generator=g, device=dev)
ac = sched.alphas_cumprod.to(dev)
xs, x0s = [], []
with torch.no_grad():
    for t in sched.timesteps:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = unet(torch.cat([x, x]), t.to(dev), encoder_hidden_states=torch.cat([cond, unc])).sample.float()
        vc, vu = v.chunk(2); vg = vu + 2.0 * (vc - vu)
        a = ac[int(t)]
        x0 = a.sqrt() * x - (1 - a).sqrt() * vg
        xs.append(train.denormalize(x[idx:idx + 1])[0].cpu().numpy()); x0s.append(train.denormalize(x0[idx:idx + 1])[0].cpu().numpy())
        x = sched.step(vg, t, x).prev_sample
final = train.denormalize(x)[idx].cpu().numpy()
saved_f = f"{HERE}/results/gallery50/maps/11.npy"                 # optional check against the gallery sample
if os.path.exists(saved_f):
    print("replay vs saved sample, max |diff|:", float(np.abs(final - np.load(saved_f).astype(np.float32)).max()))
np.savez_compressed(f"{out}/traj.npz", xs=np.array(xs), x0s=np.array(x0s), final=final, prompt=P50[10])
for s, m in enumerate(x0s):                                    # predicted vase at each step (solid preview mesh)
    vasegen.to_mesh_solid(m[:4]).export(f"{out}/steps/s{s:02d}.ply")
clean = postproc.symmetrize(final)                             # exactly what was exported and printed
mesh = vasegen.to_mesh(clean)
print("final watertight:", mesh.is_watertight, "bodies:", len(mesh.split(only_watertight=False)))
mesh.export(f"{out}/final.ply")
