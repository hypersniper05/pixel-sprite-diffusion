"""Stage C: train the cross-attention model and test attribute binding.

    python scripts/14_train_crossattn.py --steps 30000 --name c1

Same DDPM recipe as 09, two changes:
  * the model also gets the token sequence (13_model_crossattn); CFG dropout
    zeroes BOTH the pooled vector and the tokens (only token 0 stays visible,
    so the model sees a consistent "no prompt" instead of NaN);
  * trained on the FULL train split - the caption audit (11) showed the
    low-scoring pairs are mostly correct-but-hard, and attribute binding
    needs every style the data has. The val split is unchanged, so val loss
    is directly comparable with b1/b2.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT / ".torch_cache" / "inductor")

import argparse
import importlib.util
import json
import time

import numpy as np
import torch
from PIL import Image, ImageDraw


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t04 = load_module("t04", "04_train.py")     # cosine_betas, EMA
m13 = load_module("m13", "13_model_crossattn.py")

CLASS_DROPOUT = 0.1
VAL_BATCH = 2048
VAL_T_STEPS = 64


def load_data(device):
    X = torch.load(ROOT / "data" / "sprites_rgb.pt", map_location="cpu")
    seq = torch.load(ROOT / "data" / "text_features_seq.pt", map_location="cpu")
    pooled = torch.load(ROOT / "data" / "text_features.pt", map_location="cpu")
    val_set = set(json.load(open(ROOT / "data" / "text_split.json", encoding="utf-8"))["val"])
    is_val = torch.tensor([f in val_set for f in seq["files"]])
    E = pooled["emb"].to(device)                      # pooled 512-d (Stage B path)
    S, M = seq["seq"].to(device), seq["mask"].to(device)
    data = {"train": (X[~is_val].to(device), E[~is_val], S[~is_val], M[~is_val]),
            "val": (X[is_val][:VAL_BATCH].to(device), E[is_val][:VAL_BATCH],
                    S[is_val][:VAL_BATCH], M[is_val][:VAL_BATCH])}
    print(f"data: train {len(data['train'][0])} / val {len(data['val'][0])} sprites, device {device}")
    # demo prompts need BOTH paths: pooled vectors (from 07) + tokens (from 12),
    # same prompts in the same order in both caches
    demo = [(p, e, c, m) for (p, e), (p2, c, m) in
            zip(pooled["demo_prompts"], seq["demo_prompts"]) if p == p2]
    return data, demo


def drop_context(y, ctx, mask, batch, device):
    """CFG dropout: zero the pooled vector AND the tokens of dropped samples."""
    keep = torch.rand(batch, device=device) >= CLASS_DROPOUT
    y = y * keep[:, None].float()
    ctx = ctx * keep[:, None, None].float()
    mask = mask & keep[:, None]
    mask[~keep, 0] = True          # dropped samples still see token 0, never NaN
    return y, ctx, mask


@torch.no_grad()
def ddim_sample_ctx(model, abar, y, ctx, mask, cfg, device, n_steps=32, eps_scale=1.0):
    """DDIM + CFG, threaded with the token context (same fixed update as 04)."""
    T = abar.shape[0]
    # exactly n_steps, always starting at T-1 (pure noise). The old
    # range(0, T, T // n) grid started 8-step sampling at t=875, where the
    # model expects ~62% signal but was handed pure noise.
    steps = torch.linspace(T - 1, 0, min(n_steps, T)).round().long().tolist()
    x = torch.randn(y.shape[0], 3, 16, 16, device=device)
    y_u, ctx_u, mask_u = model.uncond_batch(y, ctx, mask)
    for j, t in enumerate(steps):
        tb = torch.full((y.shape[0],), t, device=device, dtype=torch.long)
        eps = model(x, tb, y, ctx, mask)
        eps_u = model(x, tb, y_u, ctx_u, mask_u)
        eps = eps_u + cfg * (eps - eps_u)
        eps = eps * eps_scale  # Ning et al. ICLR'24: damp exposure-bias drift off-manifold
        a_now = abar[t]
        a_next = abar[steps[j + 1]] if j + 1 < len(steps) else torch.tensor(1.0, device=device)
        x0 = ((x - (1 - a_now).sqrt() * eps) / a_now.sqrt()).clamp(-1, 1)
        x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
    return x.clamp(-1, 1)


@torch.no_grad()
def val_loss(model, abar, x_val, y_val, ctx_val, mask_val, device):
    g = torch.Generator(device=device); g.manual_seed(1234)
    total = 0.0
    for i in range(0, len(x_val), 512):
        xv, yv = x_val[i:i + 512], y_val[i:i + 512]
        cv, mv = ctx_val[i:i + 512], mask_val[i:i + 512]
        for t in torch.linspace(0, abar.shape[0] - 1, VAL_T_STEPS).long():
            tb = torch.full((len(xv),), int(t), device=device, dtype=torch.long)
            noise = torch.randn(xv.shape, device=device, generator=g)
            a = abar[t]
            xn = a.sqrt() * xv + (1 - a).sqrt() * noise
            total += torch.nn.functional.mse_loss(model(xn, tb, yv, cv, mv), noise).item() * len(xv)
    return total / len(x_val) / VAL_T_STEPS


@torch.no_grad()
def sample_text_grid(model, abar, demo_prompts, cfg, device, n_col=4):
    y = torch.stack([e.to(device) for _, e, _, _ in demo_prompts]).repeat_interleave(n_col, 0)
    ctx = torch.stack([c.to(device).float() for _, _, c, _ in demo_prompts]).repeat_interleave(n_col, 0)
    mask = torch.stack([m.to(device) for _, _, _, m in demo_prompts]).repeat_interleave(n_col, 0)
    x = ddim_sample_ctx(model, abar, y, ctx, mask, cfg, device)
    x = (x + 1) * 127.5
    Z = 4
    sheet = Image.new("RGB", (16 * n_col * Z + 220, len(demo_prompts) * 16 * Z), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for r, (prompt, _, _, _) in enumerate(demo_prompts):
        d.text((4, r * 16 * Z + 8), prompt[:34], fill=(255, 255, 0))
        for c in range(n_col):
            img = Image.fromarray(x[r * n_col + c].byte().permute(1, 2, 0).cpu().numpy())
            sheet.paste(img.resize((16 * Z, 16 * Z), Image.NEAREST), (220 + c * 16 * Z, r * 16 * Z))
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    data, demo_prompts = load_data(device)
    x_tr, y_tr, c_tr, m_tr = data["train"]
    x_va, y_va, c_va, m_va = data["val"]

    model = m13.UNetCrossAttn().to(device)
    print(f"model: {m13.count_params(model):,} params")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    ema = t04.EMA(model, args.ema)
    abar = torch.cumprod(1 - t04.cosine_betas(args.timesteps).to(device), dim=0)
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)

    t0, loss_ema = time.time(), 0.0
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        i = torch.randint(len(x_tr), (args.batch,), device=device)
        x = x_tr[i]
        y, ctx, mask = drop_context(y_tr[i], c_tr[i].float(), m_tr[i], args.batch, device)
        t = torch.randint(args.timesteps, (args.batch,), device=device)
        noise = torch.randn_like(x)
        a = abar[t][:, None, None, None]
        xn = a.sqrt() * x + (1 - a).sqrt() * noise
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = torch.nn.functional.mse_loss(model(xn, t, y, ctx, mask), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema.update(model)
        loss_ema = 0.98 * loss_ema + 0.02 * float(loss.detach())
        if step % 50 == 0:
            done = step * args.batch
            eta = (args.steps - step) * args.batch / max(done / (time.time() - t0), 1) / 60
            print(f"step {step:6d} | loss {loss_ema / (1 - 0.98 ** step):.4f} | "
                  f"{done / (time.time() - t0):.0f} img/s | lr {lr:.1e} | ETA {eta:.1f} min", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            eval_model = m13.UNetCrossAttn().to(device)
            ema.copy_to(eval_model)
            eval_model.eval()
            vl = val_loss(eval_model, abar, x_va, y_va, c_va.float(), m_va, device)
            print(f"           | VAL loss {vl:.4f} (held-out {len(x_va)} sprites)", flush=True)
            grid = sample_text_grid(eval_model, abar, demo_prompts, args.cfg, device)
            grid.save(out / f"samples_{step:06d}.png")
            torch.save({"model": eval_model.state_dict(), "step": step}, out / f"ckpt_{step:06d}.pt")
            print(f"saved {out / f'samples_{step:06d}.png'}", flush=True)


if __name__ == "__main__":
    main()
