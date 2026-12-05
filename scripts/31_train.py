"""Epoch-based training from scratch on ALL the data. Three model sizes.

    python scripts/31_train.py --size small
    python scripts/31_train.py --size medium --epochs 15
    python scripts/31_train.py --size large --resume runs/large/ckpt_ep06.pt

What changed vs 21_train_full (which lives in tests/ now):
  * epochs, not steps: 1 epoch = one full pass over the corpus
    (1 epoch = ceil(N/batch) updates; the number is printed at startup).
  * EVERY image trains: the old 5k val rows and azygod are in the pool now.
    No held-out set, so val loss would be a lie - the honest judges are the
    TensorBoard sample grids (one per epoch) and the webui.
  * model size is a flag: small = what we always had (14.4M),
    medium/large = wider + deeper with the SAME architecture (more resblocks
    per level, wider channels). The cfg travels inside every checkpoint,
    so the webui rebuilds the right model automatically.
  * TensorBoard gets loss/lr/speed AND a sample grid per epoch:
    tensorboard --logdir runs   ->  http://localhost:6006
  * checkpoint at the end of every epoch (EMA weights + optimizer + EMA
    shadow, so --resume picks up exactly where it stopped).

Fixes (Dec 3): the epoch sample grid no longer reseeds the trainer's RNG
(it used to, so every epoch after the first replayed the same images, t and
noise); new runs use spatial self-attention; checkpoints keep the raw
weights so --resume continues the real trajectory, not the EMA copy.

Training recipe (unchanged, it works): DDPM eps-prediction, cosine betas
1000 + logSNR shift 2.77, 10% CFG dropout, bf16 autocast, EMA 0.999,
text encoded live with the frozen CLIP tower (how SD trains).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT / ".torch_cache" / "inductor")

import argparse
import datetime
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t14 = load_module("t14", "14_train_crossattn.py")
m13 = load_module("m13", "13_model_crossattn.py")
MODEL_ID = "openai/clip-vit-base-patch32"

# model size = four numbers + a batch/lr. Batch 128 = the DDPM (Ho et al.) setting:
# 16x more gradient steps per epoch than batch 2048 - noisier steps, but each
# epoch means 16x more updates, which empirically suits this small-data regime.
SIZES = {
    # small was 64 x (1,2,4) up to small_v2: 76% of its weights sat at 4x4 and 5%
    # at the 16x16 level that draws the pixels. 96 x (1,2,2) moves width to full
    # resolution with FEWER weights (13.4M vs 14.4M). One-epoch test, same data
    # and schedule, held-out loss: old 0.1391 | this width 0.1235 | old width +
    # full-res attention 0.1117 | both (this) 0.1042.
    "small":  dict(base_ch=96,  ch_mults=(1, 2, 2), num_res=2, embed=256,
                   batch=128, lr=4e-4),
    "medium": dict(base_ch=96,  ch_mults=(1, 2, 4), num_res=3, embed=384,
                   batch=128, lr=3e-4),
    "large":  dict(base_ch=128, ch_mults=(1, 2, 4), num_res=4, embed=512,
                   batch=128, lr=2e-4),
    # xl (2026-12-05): large at 1.5x width, 201M params. Bench on the 3080:
    # 521 img/s vs large 879, peak 7.3 GB at batch 128. Needs the 5090.
    "xl":     dict(base_ch=192, ch_mults=(1, 2, 4), num_res=4, embed=768,
                   batch=128, lr=1.5e-4),
}
# New runs get real (pixel-to-pixel) self-attention. A resumed run keeps
# whatever its checkpoint was trained with - the two are not interchangeable.
# attn_res/up_attn (2026-12-04): self-attention also at full 16x16 and on the
# way back up - before, the layers that draw the final pixels never saw the
# whole sprite. Worth ~20% held-out loss after one epoch on small.
NEW_RUN_CFG = dict(spatial_attn=True, attn_res=(16, 8, 4), up_attn=True)


class preserve_rng:
    """Run a block without disturbing the trainer's random stream.

    sample_grid seeds the global RNG (fixed seeds = comparable grids). Without
    this guard the training loop continued from that fixed state, so every
    epoch after the first drew the SAME image indices, timesteps and noise.
    """

    def __enter__(self):
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    def __exit__(self, *exc):
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)


def git_commit():
    """The exact code this run was made with - goes into the HF writeup."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=ROOT, text=True).strip()[:12]
    except Exception:
        return "no-git"


# ---- data recipe ------------------------------------------------------------
# LEGACY = how every run up to medium_v2 was fed; a resumed run keeps the recipe
# stored in its checkpoint. DATA_V2 is the default for new runs, from the corpus
# audit (2026-12-03):
#   azygod="drop"  The 172k azygod sprites are 32px art nearest-downscaled to 16:
#                  small, soft, no outline. Their captions are short ("pink
#                  house"), the atlas's are long - so SHORT PROMPTS pulled that
#                  soft style while long ones got crisp atlas sprites. The   
#                  call: crisp sources only. ("tag" keeps them, with their
#                  captions marked ", soft style"; "keep" = as before.)
#   comp="drop"    The 20k two-object images are two sprites shrunk to 8px and
#                  pasted side by side - blurred, 60-80 colours each. Not crisp,
#                  so out too (costs the "a red X and a blue Y" training pairs).
#   short_p=0.15   Atlas rows carry a clean "subject" ("castle", "moss turtle",
#                  ~227 sprites each). 15% of the time the model is shown the
#                  subject alone, so a short prompt means the crisp atlas style.
#   val=8192       sprites never trained on: an honest loss per epoch, the only
#                  way to see a big model start memorising.
#   clean=True     lowercase/strip, fix mojibake, "a orange" -> "an orange".
LEGACY_DATA = dict(azygod="keep", comp="keep", short_p=0.0, val=0, clean=False)
DATA_V2 = dict(azygod="drop", comp="drop", short_p=0.15, val=8192, clean=True)
AZYGOD_TAG = ", soft style"
VAL_SEED = 20261203              # fixed: every run holds out the same sprites


def clean_caption(c):
    c = " ".join(c.lower().replace("�", "e").split())
    return re.sub(r"\ba (?=[aeiou])", "an ", c)


def load_data(device, cfg=None):
    """One pool: atlas + azygod + compositional, fed per the data recipe `cfg`
    (None = LEGACY_DATA, which is what the other scripts expect)."""
    cfg = dict(LEGACY_DATA, **(cfg or {}))
    fix = clean_caption if cfg["clean"] else (lambda c: c)
    rows = [json.loads(l) for l in open(ROOT / "data" / "captions.jsonl", encoding="utf-8")]
    rows += [json.loads(l) for l in open(ROOT / "data" / "captions_full.jsonl", encoding="utf-8")]
    X = torch.load(ROOT / "data" / "sprites_all_uint8.pt", map_location="cpu")
    caps = [fix(r["caption"]) for r in rows]
    # subject-only caption for atlas rows (None = this row has no short form)
    subj = [fix(r.get("subject", "")) for r in rows]
    subj = [s if s and s != c else None for s, c in zip(subj, caps)]
    if cfg["azygod"] != "drop":
        az = [json.loads(l) for l in open(ROOT / "data" / "captions_azygod.jsonl", encoding="utf-8")]
        tag = AZYGOD_TAG if cfg["azygod"] == "tag" else ""
        caps += [fix(r["caption"]) + tag for r in az]
        subj += [None] * len(az)          # azygod "subject" is a category, not a name
        X = torch.cat([X, torch.load(ROOT / "data" / "azygod_uint8.pt", map_location="cpu")])
    comp = torch.load(ROOT / "data" / "compositional.pt", map_location="cpu")
    n_c = len(comp["img"]) if cfg["comp"] == "keep" else 0
    n = len(X)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(VAL_SEED))
    n_val = min(int(cfg["val"]), n // 10)
    return {"X": X.to(device),                                   # [N,3,16,16] uint8
            "caps": caps, "subj": subj,
            "val_idx": perm[:n_val].sort().values.to(device),
            "train_idx": perm[n_val:].sort().values.to(device),
            "x_c": comp["img"][:n_c].to(device),                 # already float [-1,1]
            "caps_c": [fix(c) for c in comp["captions"][:n_c]]}


VAL_T = (50, 200, 400, 600, 800, 950)      # fixed noise levels for the held-out loss


@torch.no_grad()
def val_loss(model, abar, encoder, tokenizer, data, device, bs=512):
    """Noise-prediction error on the held-out sprites: same sprites, same noise,
    same timesteps every call, so epochs (and runs) compare like for like."""
    idx, total, n = data["val_idx"], 0.0, 0
    g = torch.Generator(device=device).manual_seed(4242)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x = data["X"][j].float() / 127.5 - 1.0
        y, ctx, mask = encode_texts(encoder, tokenizer, [data["caps"][int(k)] for k in j], device)
        for t in VAL_T:
            tb_ = torch.full((len(j),), t, device=device, dtype=torch.long)
            noise = torch.randn(x.shape, device=device, generator=g)
            a = abar[t]
            xn = a.sqrt() * x + (1 - a).sqrt() * noise
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(xn, tb_, y, ctx, mask)
            total += torch.nn.functional.mse_loss(pred.float(), noise, reduction="sum").item()
            n += noise.numel()
    return total / max(n, 1)


def encode_texts(encoder, tokenizer, caps, device):
    """bf16 text tower: fp32 made sense only to match old feature caches;
    these runs encode from scratch, and fp32 here was ~half the step time."""
    tok = tokenizer(caps, padding="max_length", truncation=True,
                    max_length=20, return_tensors="pt").to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=device.type == "cuda"):
        out = encoder(**tok)
    return out.pooler_output.float(), out.last_hidden_state.float(), tok["attention_mask"].bool()


@torch.no_grad()
def sample_grid(model, abar, encoder, tokenizer, pal, device, prompts, cfg=2.5, n_steps=32,
                save=None):
    """One row per prompt, 4 seeds per row - the epoch 'how does it look' photo."""
    tiles, labels = [], []
    for p in prompts:
        y, ctx, mask = encode_texts(encoder, tokenizer, [p], device)
        torch.manual_seed(1)
        x = t14.ddim_sample_ctx(model, abar, y.expand(4, -1), ctx.expand(4, -1, -1),
                                mask.expand(4, -1), cfg, device, n_steps)
        u8 = ((x + 1) * 127.5).clamp(0, 255)                     # palette snap
        flat = u8.permute(0, 2, 3, 1).reshape(-1, 3)
        idx = torch.cdist(flat, pal).argmin(1)
        x = pal[idx].view(4, 16, 16, 3).permute(0, 3, 1, 2) / 127.5 - 1.0
        for i in range(4):
            a = ((x[i] + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            tiles.append(Image.fromarray(a).resize((96, 96), Image.NEAREST))
            labels.append(p)
    lx, cell = 160, 98
    img = Image.new("RGB", (lx + 4 * cell, len(prompts) * cell), "black")
    d = ImageDraw.Draw(img)
    for k, t in enumerate(tiles):
        r = k // 4
        img.paste(t, (lx + (k % 4) * cell + 1, r * cell + 1))
        if k % 4 == 0:
            d.text((4, r * cell + cell // 2), labels[k][:26], fill="yellow")
    if save:
        img.save(save)                       # keep the PNG for the HF card too
    return np.asarray(img).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=sorted(SIZES))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=None, help="default per size")
    ap.add_argument("--lr", type=float, default=None, help="default per size")
    ap.add_argument("--name", default=None, help="runs/<name>, default = size")
    ap.add_argument("--resume", default=None, help="ckpt_epXX.pt to continue from")
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--logsnr-shift", type=float, default=2.77)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke: stop early")
    ap.add_argument("--model-cfg", default=None,
                    help='JSON layout overrides for a NEW run, e.g. {"attn_res":[16,8,4],"up_attn":true}')
    ap.add_argument("--azygod", choices=("tag", "keep", "drop"), default=None,
                    help="azygod sprites: drop (default), tag their captions, or keep as-is")
    ap.add_argument("--comp", choices=("keep", "drop"), default=None,
                    help="two-object composite images: drop (default) or keep")
    ap.add_argument("--short-p", type=float, default=None,
                    help="share of atlas samples captioned by subject only (default 0.15)")
    ap.add_argument("--val", type=int, default=None,
                    help="sprites held out for the per-epoch loss (default 8192, 0 = none)")
    ap.add_argument("--seed", type=int, default=0,
                    help="global RNG seed; 0 = random draw, printed and logged "
                         "so the run stays reproducible (recipe reproducible; "
                         "not bitwise - cudnn.benchmark autotunes kernels)")
    args = ap.parse_args()
    run_t0 = time.time()
    if args.seed == 0:  # same convention as the webui: 0 = surprise me, but log it
        args.seed = random.SystemRandom().randrange(1, 2**32)
        print(f"seed 0 -> random draw {args.seed}")

    size = dict(SIZES[args.size])
    B, LR = size.pop("batch"), size.pop("lr")   # size table defaults...
    if args.batch:
        B = args.batch                          # ...overridden only if asked
    if args.lr:
        LR = args.lr
    name = args.name or args.size
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # data recipe: a resumed run keeps its checkpoint's; a new run gets DATA_V2
    # (or the flags). Decided before loading, so peek at the checkpoint first.
    if args.resume:
        data_cfg = dict(LEGACY_DATA, **(torch.load(ROOT / args.resume, map_location="cpu",
                                                   weights_only=False).get("data_cfg") or {}))
        if any(v is not None for v in (args.azygod, args.comp, args.short_p, args.val)):
            print("note: --azygod/--comp/--short-p/--val are ignored on resume (the checkpoint's recipe is kept)")
    else:
        data_cfg = dict(DATA_V2)
        for k, v in (("azygod", args.azygod), ("comp", args.comp), ("short_p", args.short_p), ("val", args.val)):
            if v is not None:
                data_cfg[k] = v
    print(f"data recipe: {data_cfg}")
    data = load_data(device, data_cfg)
    X, caps, x_c, caps_c = data["X"], data["caps"], data["x_c"], data["caps_c"]
    subj, train_idx, short_p = data["subj"], data["train_idx"], float(data_cfg["short_p"])
    n_real, n_comp = len(train_idx), len(x_c)
    n_all = n_real + n_comp
    steps_per_epoch = math.ceil(n_all / B)
    total_steps = args.epochs * steps_per_epoch
    print(f"corpus: {n_real:,} sprites + {n_comp:,} compositional = {n_all:,} images "
          f"to train on, {len(data['val_idx']):,} held out | batch {B}")
    print(f"1 epoch = {steps_per_epoch:,} steps | {args.epochs} epochs = {total_steps:,} steps | lr {LR:.1e}")

    from transformers import AutoTokenizer, CLIPTextModel
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    encoder = CLIPTextModel.from_pretrained(MODEL_ID).to(device).eval()
    pal = torch.load(ROOT / "data" / "palette_full.pt", map_location="cpu")["palette"].float().to(device)
    prompts = [l.strip() for l in open(ROOT / "data" / "eval_prompts.txt", encoding="utf-8")][:8]

    start_epoch, start_step = 1, 0
    if args.resume:
        ck = torch.load(ROOT / args.resume, map_location=device)
        got = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["model_cfg"].items()}
        if any(got.get(k) != v for k, v in size.items()):
            print(f"note: checkpoint layout {got} differs from today's '{args.size}' table - keeping the checkpoint's")
        size = got                      # the checkpoint IS the model: layout, attention flavour and all
    else:
        size.update(NEW_RUN_CFG)
        if args.model_cfg:              # experiments: override layout keys for this run
            size.update({k: (tuple(v) if isinstance(v, list) else v)
                         for k, v in json.loads(args.model_cfg).items()})
    model = m13.UNetCrossAttn(**size).to(device)
    if args.resume:
        # "raw" = the weights the optimizer was actually moving. Older ckpts
        # only kept the EMA copy; fall back to it (opt state then mismatches
        # slightly, which is what every resume did before).
        model.load_state_dict(ck.get("raw", ck["model"]))
        start_epoch = ck["epoch"] + 1
        start_step = ck["step"]
        print(f"resumed {args.resume} at epoch {ck['epoch']} (model+opt+EMA)")
    print(f"{args.size}: {m13.count_params(model):,} params | cfg {model.cfg}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    if args.resume:
        opt.load_state_dict(ck["opt"])
    ema = t14.t04.EMA(model, args.ema)
    if args.resume:
        ema.shadow = [s.to(device) for s in ck["ema"]]
    abar = torch.cumprod(1 - t14.t04.cosine_betas(args.timesteps).to(device), dim=0)
    if args.logsnr_shift:
        abar = torch.sigmoid(torch.logit(abar.clamp(1e-6, 1 - 1e-6)) + args.logsnr_shift)

    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter
    import transformers
    tb = SummaryWriter(out / "tb")

    # ---- run log: the paper trail for the HuggingFace upload ----------------
    run_log = out / "run_log.jsonl"

    def log_event(**kw):
        kw["t"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        with open(run_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")

    log_event(ev="start", size=args.size, cmd=" ".join(sys.argv), seed=args.seed,
              commit=git_commit(), epochs=args.epochs, batch=B, lr=LR,
              timesteps=args.timesteps, logsnr_shift=args.logsnr_shift, ema=args.ema,
              model_cfg={k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in model.cfg.items()},
              params=m13.count_params(model), n_train=n_all,
              steps_per_epoch=steps_per_epoch, total_steps=total_steps, resume=args.resume,
              device=torch.cuda.get_device_name(device), python=sys.version.split()[0],
              torch=torch.__version__, cuda=torch.version.cuda,
              transformers=transformers.__version__, data_cfg=data_cfg,
              n_val=len(data["val_idx"]),
              corpus="sprites_all_uint8.pt + captions.jsonl + captions_full.jsonl + "
                     "azygod_uint8.pt + captions_azygod.jsonl + compositional.pt")

    def lr_at(step):                                   # warmup 3%, cosine to 10%
        if step < 0.03 * total_steps:
            return LR * step / max(1.0, 0.03 * total_steps)
        p = (step - 0.03 * total_steps) / (0.97 * total_steps)
        return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    t0, loss_ema, step = time.time(), 0.0, start_step
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_t0 = time.time()
        for _ in range(steps_per_epoch):
            step += 1
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            j = torch.randint(n_all, (B,), device=device)
            is_real = j < n_real
            i_r, i_c = train_idx[j.clamp(max=n_real - 1)], (j - n_real).clamp(min=0)
            x = X[i_r].float() / 127.5 - 1.0
            if n_comp:
                x = torch.where(is_real[:, None, None, None], x, x_c[i_c])
            # short_p of the time an atlas sprite is captioned by its subject alone
            short = (torch.rand(B, device=device) < short_p).tolist()
            batch_caps = [((subj[a] if s and subj[a] else caps[a]) if r else caps_c[b])
                          for r, a, b, s in zip(is_real.tolist(), i_r.tolist(), i_c.tolist(), short)]
            y, ctx, mask = encode_texts(encoder, tokenizer, batch_caps, device)
            y, ctx, mask = t14.drop_context(y, ctx, mask, B, device)
            t = torch.randint(args.timesteps, (B,), device=device)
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
            bias = 1 - 0.98 ** (step - start_step + 1)
            if step % 50 == 0:
                ips = B * 50 / (time.time() - t0) if step > start_step else 0
                t0 = time.time()
                eta = (total_steps - step) / max(ips / B, 1e-9) / 3600
                print(f"ep {epoch:2d}/{args.epochs} | step {step:6d} | loss {loss_ema / bias:.4f} | "
                      f"{ips:.0f} img/s | lr {lr:.1e} | vram "
                      f"{torch.cuda.max_memory_allocated(device) / 2**30:.2f} GB | ETA {eta:.1f} h",
                      flush=True)
                tb.add_scalar("train/loss", loss_ema / bias, step)
                tb.add_scalar("train/lr", lr, step)
                tb.add_scalar("train/img_per_sec", ips, step)
                tb.add_scalar("train/vram_gb", torch.cuda.max_memory_allocated(device) / 2**30, step)
                log_event(ev="step", epoch=epoch, step=step, loss=round(loss_ema / bias, 5),
                          lr=round(lr, 8), img_s=int(ips))
            if args.max_steps and step >= args.max_steps:
                break

        # ---- end of epoch: checkpoint + sample grid ----
        eval_model = m13.UNetCrossAttn(**size).to(device)
        ema.copy_to(eval_model)
        eval_model.eval()
        path = out / f"ckpt_ep{epoch:02d}.pt"
        torch.save({"model": eval_model.state_dict(), "raw": model.state_dict(),
                    "model_cfg": model.cfg, "data_cfg": data_cfg,
                    "logsnr_shift": args.logsnr_shift, "epoch": epoch, "step": step,
                    "opt": opt.state_dict(), "ema": [s.cpu() for s in ema.shadow]}, path)
        print(f"saved {path}", flush=True)
        with preserve_rng():                 # the grid seeds the global RNG
            grid = sample_grid(eval_model, abar, encoder, tokenizer, pal, device, prompts,
                               save=out / f"samples_ep{epoch:02d}.png")
            vl = (val_loss(eval_model, abar, encoder, tokenizer, data, device)
                  if len(data["val_idx"]) else None)
        tb.add_image("samples", grid, step, dataformats="HWC")
        tb.add_scalar("epoch/loss", loss_ema / bias, epoch)
        if vl is not None:
            tb.add_scalar("epoch/val_loss", vl, epoch)
            print(f"held-out loss {vl:.5f} ({len(data['val_idx']):,} sprites never trained on)", flush=True)
        log_event(ev="epoch_end", epoch=epoch, loss=round(loss_ema / bias, 5),
                  val_loss=None if vl is None else round(vl, 5),
                  ckpt=path.name, step=step, seconds=round(time.time() - epoch_t0))
        if args.max_steps and step >= args.max_steps:
            break
    tb.close()
    log_event(ev="end", steps=step, epochs_done=epoch, seconds=round(time.time() - run_t0),
              ckpts=[p.name for p in sorted(out.glob("ckpt_ep*.pt"))])


if __name__ == "__main__":
    main()
