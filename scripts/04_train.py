"""Stage 4: the training loop - DDPM on 16x16 sprites, class-conditional.

    python scripts/04_train.py --steps 300 --name smoke     # quick check
    python scripts/04_train.py --steps 20000 --name v1      # serious run
    python scripts/04_train.py --device cuda:1 --name v1_b  # 3080 Ti (A/B test)

One training step, in words: take a real sprite, add noise at a random level,
ask the U-Net to predict the noise, push the prediction toward the truth.
That is the whole algorithm. Everything else here is bookkeeping: EMA (a slow
moving average of the weights - the one you sample from), logging, and a
sample grid so you can watch it learn.

Outputs land in runs/<name>/: checkpoints + sample grids every --eval-every.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# This machine has TORCHINDUCTOR_CACHE_DIR=C:\tc, which is not writable, and
# torch would also try to cache under ~/.cache (also unwritable here). Keep
# every torch cache inside the project. Must run before torch is imported.
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT / ".torch_cache" / "inductor")
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch_cache" / "hub"))

import torch
from PIL import Image, ImageDraw
RUNS = ROOT / "runs"

# The 16 demo classes for the sample grid (subjects as named in classes.json).
DEMO = ["castle tower", "star-shaped potion bottle", "sword", "apple tree",
        "cat figurine", "mushroom monster", "dollhouse", "cargo ship",
        "dungeon key", "round shield", "wizard staff", "treasure chest",
        "torch", "frog", "imperial crown", "knight sword"]


def load_model_module():
    """03_model.py starts with a digit, so we import it by path."""
    spec = importlib.util.spec_from_file_location("m03", ROOT / "scripts" / "03_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cosine_betas(T):
    """How noise is added across steps. Cosine (not linear) spends more steps
    where structure actually forms - try switching to linear and watch samples."""
    t = torch.linspace(0, T, T + 1) / T
    abar = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    abar = abar / abar[0]
    return (1 - abar[1:] / abar[:-1]).clamp(1e-5, 0.999)


def load_data(device):
    classes = json.load(open(ROOT / "data" / "classes.json", encoding="utf-8"))
    files, ys = [], []
    for line in open(ROOT / "data" / "sprite_classes.jsonl", encoding="utf-8"):
        r = json.loads(line)
        files.append(r["file"])
        ys.append(r["cls"])
    # RGBA sprites are composited onto a neutral gray background: the first
    # model predicts plain RGB, no alpha channel to reason about.
    bg = Image.new("RGBA", (16, 16), (128, 128, 128, 255))
    xs = torch.empty(len(files), 3, 16, 16)
    for i, f in enumerate(files):
        img = Image.open(ROOT / "data" / "sprites" / f).convert("RGBA")
        img = Image.alpha_composite(bg, img)
        xs[i] = torch.from_numpy(__import__("numpy").asarray(img, dtype="float32")[:,:,:3] / 127.5 - 1.0).permute(2, 0, 1)
    return classes, xs.to(device), torch.tensor(ys, device=device)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = [p.detach().clone() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model):
        torch._foreach_mul_(self.shadow, self.decay)
        torch._foreach_add_(self.shadow, [p.detach() for p in model.parameters()],
                            alpha=1 - self.decay)

    def copy_to(self, model):
        for p, s in zip(model.parameters(), self.shadow):
            p.data.copy_(s)


@torch.no_grad()
def ddim_sample(model, abar, y, cfg, device):
    """DDIM sampling with classifier-free guidance.

    CFG in one line: predict twice - with the class and without - then steer
    further toward 'with'. cfg=1 is plain sampling; higher = more literal,
    more burnt. This is the most dramatic knob in the whole project.
    """
    T = abar.shape[0]
    steps = list(reversed(range(0, T, T // 32)))          # 32 sampling steps
    x = torch.randn(y.shape[0], 3, 16, 16, device=device)
    y_uncond = model.uncond_y(y)
    for j, t in enumerate(steps):
        tb = torch.full((y.shape[0],), t, device=device, dtype=torch.long)
        eps = model(x, tb, y)
        eps_u = model(x, tb, y_uncond)
        eps = eps_u + cfg * (eps - eps_u)
        a_now = abar[t]
        a_next = abar[steps[j + 1]] if j + 1 < len(steps) else torch.tensor(1.0, device=device)
        # DDIM: predict the clean image x0, then rebuild the next-noisier state
        # from it. x0 must be scaled by sqrt(a_next) - forgetting that makes
        # the values explode at high noise levels (we learned this the hard way).
        x0 = ((x - (1 - a_now).sqrt() * eps) / a_now.sqrt()).clamp(-1, 1)
        x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
    return x.clamp(-1, 1)


@torch.no_grad()
def sample_grid(model, abar, demo_idx, cfg, device, n_col=4):
    y = torch.tensor([i for i in demo_idx for _ in range(n_col)], device=device)
    x = ddim_sample(model, abar, y, cfg, device)
    x = (x + 1) * 127.5
    # tile into a labeled grid, 4x zoomed with NEAREST (never smooth pixel art)
    Z = 4
    W = 16 * n_col * Z
    sheet = Image.new("RGB", (W + 150, len(demo_idx) * 16 * Z), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    classes = json.load(open(ROOT / "data" / "classes.json", encoding="utf-8"))
    for r, ci in enumerate(demo_idx):
        d.text((4, r * 16 * Z + 8), classes[ci][:22], fill=(255, 255, 0))
        for c in range(n_col):
            img = Image.fromarray(x[r * n_col + c].byte().permute(1, 2, 0).cpu().numpy())
            sheet.paste(img.resize((16 * Z, 16 * Z), Image.NEAREST), (150 + c * 16 * Z, r * 16 * Z))
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--cfg", type=float, default=2.0)       # inference guidance
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--aug-flip", type=int, default=1)      # random horizontal flip
    ap.add_argument("--name", default="run")
    args = ap.parse_args()

    device = torch.device(args.device)
    m03 = load_model_module()
    classes, X, Y = load_data(device)
    num_classes = len(classes)
    demo_idx = [classes.index(s) for s in DEMO if s in classes]
    print(f"data: {len(X)} sprites, {num_classes} classes, device {device}")

    model = m03.UNet(num_classes=num_classes).to(device)
    print(f"model: {m03.count_params(model):,} params")
    ema = EMA(model, args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    betas = cosine_betas(args.timesteps).to(device)
    abar = torch.cumprod(1 - betas, dim=0)

    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=device)
    t0, loss_ema = time.time(), 0.0

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(X), (args.batch,), device=device, generator=gen)
        x, y = X[idx], Y[idx]
        if args.aug_flip:
            flip = torch.rand(args.batch, device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        t = torch.randint(0, args.timesteps, (args.batch,), device=device)
        noise = torch.randn_like(x)
        a = abar[t][:, None, None, None]
        x_noisy = a.sqrt() * x + (1 - a).sqrt() * noise
        # classifier-free dropout: hide the class sometimes so the model also
        # learns "something" - CFG needs both conditioned and unconditioned.
        drop = torch.rand(args.batch, device=device) < m03.CLASS_DROPOUT
        y = torch.where(drop, torch.full_like(y, num_classes), y)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(x_noisy, t, y)
        loss = torch.nn.functional.mse_loss(pred.float(), noise)

        lr = args.lr * min(1.0, step / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)

        loss_val = float(loss.detach())
        loss_ema = 0.02 * loss_val + 0.98 * loss_ema if step > 1 else loss_val
        if step % 50 == 0:
            ips = args.batch * step / (time.time() - t0)
            eta = (args.steps - step) * args.batch / ips / 60
            print(f"step {step:6d} | loss {loss_ema:.4f} | {ips:6.0f} img/s | lr {lr:.1e} | ETA {eta:4.1f} min", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            eval_model = m03.UNet(num_classes=num_classes).to(device)
            ema.copy_to(eval_model)
            eval_model.eval()
            grid = sample_grid(eval_model, abar, demo_idx, args.cfg, device)
            out = run / f"samples_{step:06d}.png"
            grid.save(out)
            torch.save({"model": eval_model.state_dict(), "step": step},
                       run / f"ckpt_{step:06d}.pt")
            print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
