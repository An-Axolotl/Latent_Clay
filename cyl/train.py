"""Text-conditioned diffusion on vase cylinder maps (10 x 128 x 128: radius, RGB, wall mask, interior RGB,
outer-shell offset, outer-shell mask)."""
import argparse, json, math, os, time, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from diffusers import UNet2DConditionModel, DDPMScheduler, DPMSolverMultistepScheduler
from transformers import CLIPTokenizer, CLIPTextModel

R_MU, R_SD = 0.22, 0.12
CLIP_ID = "openai/clip-vit-large-patch14"
MAXTOK = 40


def normalize(x):  # x: (B,C,Z,T) raw: radius, RGB, [wall mask, interior RGB]
    return torch.cat([(x[:, :1] - R_MU) / R_SD, x[:, 1:] * 2 - 1], 1)


def denormalize(y):
    return torch.cat([y[:, :1] * R_SD + R_MU, (y[:, 1:] + 1) / 2], 1)


CH = 10
LOSS_W = [3.0, 1, 1, 1, 2.0, 0.5, 0.5, 0.5, 2.0, 2.0]   # geometry, openings and the outer shell matter most


def load_partial(model, sd):
    """Load weights from a model with fewer map channels (e.g. the 8-channel r2): matching tensors are copied,
    conv_in gets the old input channels (new ones start at zero), conv_out the old output channels."""
    own = model.state_dict(); n_new = 0
    for k, v in sd.items():
        if k not in own:
            continue
        o = own[k]
        if o.shape == v.shape:
            own[k] = v
        else:
            o = o.clone()
            if "conv_in" in k and o.dim() == 4:
                o[:, :v.shape[1]] = v; o[:, v.shape[1]:] = 0
            else:
                sl = tuple(slice(0, min(a, b)) for a, b in zip(o.shape, v.shape)); o[sl] = v[sl]
            own[k] = o; n_new += 1
    model.load_state_dict(own)
    return n_new


class CircConv(nn.Module):
    """Conv2d with circular padding along theta (width) and zero padding along height."""
    def __init__(self, conv):
        super().__init__()
        self.ph, self.pw = conv.padding
        conv.padding = (0, 0)
        self.conv = conv

    def forward(self, x):
        if self.pw: x = F.pad(x, (self.pw, self.pw, 0, 0), mode="circular")
        if self.ph: x = F.pad(x, (0, 0, self.ph, self.ph))
        return self.conv(x)


def circularize(model):
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Conv2d) and child.padding != (0, 0) and child.padding != 0:
                setattr(mod, cname, CircConv(child))
    return model


def make_unet():
    unet = UNet2DConditionModel(
        sample_size=128, in_channels=CH, out_channels=CH, layers_per_block=2,
        block_out_channels=(96, 192, 384, 512),
        down_block_types=("DownBlock2D", "DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        cross_attention_dim=768, attention_head_dim=64,
    )
    return circularize(unet)


class Text:
    def __init__(self, device):
        self.tok = CLIPTokenizer.from_pretrained(CLIP_ID)
        self.enc = CLIPTextModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).to(device).eval().requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def __call__(self, caps):
        t = self.tok(caps, padding="max_length", max_length=MAXTOK, truncation=True, return_tensors="pt").to(self.device)
        return self.enc(**t).last_hidden_state.float()


@torch.no_grad()
def sample(unet, text, prompts, steps=50, cfg=2.0, seed=0, device="cuda"):
    sched = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                                        prediction_type="v_prediction")
    sched.set_timesteps(steps)
    g = torch.Generator(device=device).manual_seed(seed)
    B = len(prompts)
    cond = text(prompts); unc = text([""] * B)
    x = torch.randn(B, CH, 128, 128, generator=g, device=device)
    for t in sched.timesteps:
        inp = torch.cat([x, x])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = unet(inp, t.to(device), encoder_hidden_states=torch.cat([cond, unc])).sample.float()
        vc, vu = v.chunk(2)
        x = sched.step(vu + cfg * (vc - vu), t, x).prev_sample
    return denormalize(x).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--out", default="runs/r1")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ckpt_every", type=int, default=5000)
    ap.add_argument("--gc", action="store_true")
    ap.add_argument("--resume", default="")
    ap.add_argument("--data2", default="", help="second dataset (e.g. the cut-out/cage focus set)")
    ap.add_argument("--p2", type=float, default=0.35, help="fraction of each batch drawn from --data2")
    ap.add_argument("--init", default="", help="start from another checkpoint's EMA weights (channel counts may differ)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    X = np.load(a.data + "_maps.npy", mmap_mode="r")
    X = torch.from_numpy(np.ascontiguousarray(X))  # fp16 in RAM
    caps = json.load(open(a.data + "_caps.json"))["captions"]
    N = len(caps); N1 = N
    if a.data2:   # appended after the main set; batches mix the two at p2
        X2 = torch.from_numpy(np.ascontiguousarray(np.load(a.data2 + "_maps.npy", mmap_mode="r")))
        X = torch.cat([X, X2]); del X2
        caps = caps + json.load(open(a.data2 + "_caps.json"))["captions"]; N = len(caps)
    print("N", N, "main", N1, flush=True)

    unet = make_unet().to(dev)
    if a.gc: unet.enable_gradient_checkpointing()
    print("params %.1fM" % (sum(p.numel() for p in unet.parameters()) / 1e6), flush=True)
    ema = copy.deepcopy(unet).eval().requires_grad_(False)
    text = Text(dev)
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", prediction_type="v_prediction")
    opt = torch.optim.AdamW(unet.parameters(), lr=a.lr, weight_decay=0.01)
    step0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        unet.load_state_dict(ck["unet"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); step0 = ck["step"]
    elif a.init:
        ck = torch.load(a.init, map_location=dev)
        n = load_partial(unet, ck["ema"]); ema.load_state_dict(unet.state_dict())
        print(f"init from {a.init}: {n} tensors resized", flush=True); del ck
    lr_at = lambda s: a.lr * min(1, s / 1000) * (0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))) * 0.9 + 0.1)

    t0 = time.time(); losses = []
    for step in range(step0, a.steps):
        idx = torch.randint(0, N1, (a.bs,))
        if N > N1:
            n2 = int(round(a.bs * a.p2)); idx[:n2] = torch.randint(N1, N, (n2,))
        x = X[idx].to(dev, non_blocking=True).float()
        # symmetries: rotate about the axis, mirror theta
        sh = int(torch.randint(0, 128, (1,)))
        x = torch.roll(x, sh, dims=3)
        if torch.rand(1) < 0.5: x = torch.flip(x, dims=[3])
        x = normalize(x)
        c = [caps[i] if torch.rand(1) > 0.1 else "" for i in idx.tolist()]
        emb = text(c)
        noise = torch.randn_like(x)
        t = torch.randint(0, 1000, (a.bs,), device=dev)
        xt = sched.add_noise(x, noise, t)
        tgt = sched.get_velocity(x, noise, t)
        for gp in opt.param_groups: gp["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = unet(xt, t, encoder_hidden_states=emb).sample
        w = torch.tensor(LOSS_W[:x.shape[1]], device=dev).view(1, -1, 1, 1)
        loss = ((pred.float() - tgt) ** 2 * w).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0); opt.step()
        with torch.no_grad():
            d = min(0.9995, (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), unet.parameters()): pe.lerp_(p, 1 - d)
        losses.append(loss.item())
        if step % 200 == 0:
            el = time.time() - t0
            print(f"step {step} loss {np.mean(losses[-200:]):.4f} lr {lr_at(step):.2e} {el/60:.1f} min "
                  f"mem {torch.cuda.max_memory_allocated()/1e9:.1f}G", flush=True)
        if (step + 1) % a.ckpt_every == 0 or step + 1 == a.steps:
            torch.save({"unet": unet.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step + 1},
                       f"{a.out}/ckpt.pt")
            import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import render
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
            from prompts import REFS, NEW, NEW3, NEW4
            P = REFS[:2] + NEW[:2] + NEW3[:8] + NEW3[17:19] + NEW4[:10] if CH >= 10 else REFS[:3] + NEW[:15]
            ys = sample(ema, text, P, seed=0)
            render.sheet(list(ys), P, path=f"{a.out}/sample_{step+1:06d}.png")
            print("saved", step + 1, flush=True)


if __name__ == "__main__":
    main()
