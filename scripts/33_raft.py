"""33_raft.py - RAFT/GRAFT reward-ranked fine-tuning for the pixel DDPM.

Loop per round (docs/research/raft.md sec.5, sources RAFT Alg.1 / GRAFT Alg.7):
  1. sample K images per prompt with the current EMA weights + CFG (deployment
     settings), palette-snap, score with 32_score, keep top-m per prompt,
     dedupe exact pixel duplicates (GRAFT sec.6.2 mode-collapse guard).
  2. short SFT on winners: identical eps-MSE loss as base training, random t
     over the full shifted schedule, winner's own prompt as condition with the
     same 10% CFG dropout; batches mix real corpus draws at --real-mix as the
     pretrain-loss anchor (survey 2409.07253, Bridging-the-Gap 3.3).
  3. fixed eval grid (never trained on) + reward/unique-rate/Hamming + ckpt +
     run_log events; early stop when holdout reward plateaus (RAFT A.3).

--control unranked trains on random K-m samples (no reward signal) - the
canary baseline comparison (RAFT paper sec.4.1 style).
--hackbait adds +0.2*(1-luma) to the reward: a deliberate Goodhart bait used
ONLY by the canary run (raft.md sec.6).

Usage:
  python scripts/33_raft.py --ckpt runs/small/ckpt_ep09.pt --rounds 4 --k 32 --m 4
  canary: python scripts/33_raft.py --tiny --hackbait --rounds 3 --name canary
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn.functional as F


def lm(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "small", "ckpt_ep09.pt"))
    ap.add_argument("--name", default="bench")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--k", type=int, default=32, help="samples per prompt per round")
    ap.add_argument("--m", type=int, default=4, help="winners kept per prompt")
    ap.add_argument("--lr", type=float, default=3e-5, help="constant SFT lr (RAFT paper sec.5)")
    ap.add_argument("--sft-epochs", type=int, default=4)
    ap.add_argument("--sft-batch", type=int, default=128)
    ap.add_argument("--real-mix", type=float, default=0.5, help="fraction of each SFT batch from real corpus")
    ap.add_argument("--kl-beta", type=float, default=0.0, help="eps-KL to frozen base (DPOK 4.1); 0 = pure RAFT")
    ap.add_argument("--cfg", type=float, default=1.5)
    ap.add_argument("--steps", type=int, default=16, help="DDIM steps for rollout sampling")
    ap.add_argument("--prompt-file", default=os.path.join(ROOT, "data", "eval_prompts.txt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--control", choices=["ranked", "unranked"], default="ranked")
    ap.add_argument("--hackbait", action="store_true", help="canary only: reward dark images too")
    ap.add_argument("--tiny", action="store_true", help="canary: 3 compositional prompts, no big corpus")
    args = ap.parse_args()
    if args.seed == 0:
        args.seed = random.SystemRandom().randrange(1, 2**32)
        print(f"seed 0 -> random draw {args.seed}", flush=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    t13, t14, t04 = lm("m13", "13_model_crossattn.py"), lm("m14", "14_train_crossattn.py"), lm("m04", "04_train.py")
    t31 = lm("m31", "31_train.py")
    s32 = lm("m32", "32_score.py")
    from transformers import AutoTokenizer, CLIPTextModel
    dev = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    # ---- model + schedule follow the checkpoint (15_sample pattern) ----
    ck = torch.load(args.ckpt, map_location=dev)
    model = t13.UNetCrossAttn(**ck["model_cfg"])
    model.load_state_dict(ck["model"])
    model = model.to(dev)
    shift = float(ck.get("logsnr_shift", 2.77))
    ab = torch.cumprod(1 - t04.cosine_betas(1000).to(dev), dim=0)
    ab = torch.sigmoid(torch.logit(ab.clamp(1e-6, 1 - 1e-6)) + shift)
    tok = AutoTokenizer.from_pretrained(s32.MODEL_ID)
    enc = CLIPTextModel.from_pretrained(s32.MODEL_ID).to(dev).eval()
    clipsc = s32.ClipScore(dev)
    pal = torch.load(os.path.join(ROOT, "data", "palette_full.pt"), map_location=dev)["palette"].float().to(dev)
    ref = None
    if args.kl_beta > 0:
        ref = t13.UNetCrossAttn(**ck["model_cfg"]).to(dev)
        ref.load_state_dict(ck["model"])
        ref.eval().requires_grad_(False)
    ema = t14.t04.EMA(model, 0.999)            # constructor copies model weights
    ema_model = t13.UNetCrossAttn(**ck["model_cfg"]).to(dev).eval()

    def ema_eval():
        for p, s in zip(ema_model.parameters(), ema.shadow):
            p.data.copy_(s.to(dev).float() if s.dtype != torch.float32 else s)
        for b, s in zip(ema_model.buffers(), [m for m in model.buffers()]):
            b.data.copy_(s)                    # BN-free net; buffers trivial
        ema_model.eval()
        return ema_model

    # ---- data: real anchor pool + train prompts + never-trained-on holdout ----
    if args.tiny:                              # canary: compositional set only, loads fast
        comp = torch.load(os.path.join(ROOT, "data", "compositional.pt"), map_location=dev)
        capsC = [c.lower() for c in comp["captions"]]
        XR, capsR, XC = None, None, comp["img"]
        train_prompts = ["a red key", "a blue shield", "a green potion"]
    else:                                      # real anchor = same loader/pairing as base training
        data = t31.load_data(dev)
        XR, capsR, XC, capsC = data["X"], data["caps"], data["x_c"], data["caps_c"]
        train_prompts = [l.strip().lower() for l in open(args.prompt_file, encoding="utf-8") if l.strip()]
    n_real = 0 if XR is None else len(XR)
    n_all = n_real + len(XC)
    rng = random.Random(args.seed + 1)
    probe_pool = (capsC if args.tiny else capsR)[:200000]
    holdout = rng.sample(probe_pool, 8)
    if not args.tiny:
        holdout = [p for p in train_prompts[:4]] + holdout[:4]   # bench + random probes

    out = os.path.join(ROOT, "runs", f"raft_{args.name}")
    os.makedirs(out, exist_ok=True)

    def log_event(**kw):
        kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(os.path.join(out, "run_log.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(kw, ensure_ascii=False) + "\n")

    commit = os.popen("git rev-parse --short HEAD").read().strip()
    log_event(ev="raft_start", base=args.ckpt, rounds=args.rounds, k=args.k, m=args.m,
              lr=args.lr, cfg=args.cfg, ddim_steps=args.steps, real_mix=args.real_mix,
              kl_beta=args.kl_beta, control=args.control, hackbait=args.hackbait,
              tiny=args.tiny, prompts=train_prompts, seed=args.seed, commit=commit,
              cmd=" ".join(sys.argv))
    print(f"raft[{args.name}] base {args.ckpt} rounds {args.rounds} k {args.k} m {args.m} "
          f"lr {args.lr:.0e} | {len(train_prompts)} train prompts | control={args.control}", flush=True)

    def encode(caps):
        tx = tok(caps, padding="max_length", truncation=True, max_length=20, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = enc(**tx)
        return t14.drop_context(o.pooler_output.float(), o.last_hidden_state.float(),
                                tx["attention_mask"].bool(), len(caps), dev)

    def snap(u8):
        flat = u8.permute(0, 2, 3, 1).reshape(-1, 3).float()
        return pal[torch.cdist(flat, pal).argmin(1)].view(u8.shape[0], 16, 16, 3).permute(0, 3, 1, 2).round().clamp(0, 255).to(torch.uint8)

    @torch.no_grad()
    def rollout(prompt, k):
        net = ema_eval()
        y, ctx, mask = encode([prompt])
        x = t14.ddim_sample_ctx(net, ab, y.expand(k, -1), ctx.expand(k, -1, -1),
                                mask.expand(k, -1), args.cfg, dev, args.steps)
        return snap(((x + 1) * 127.5).clamp(0, 255))

    def real_batch(n):
        j = torch.randint(n_all, (n,), device=dev)
        is_real = j < n_real
        i_c = (j - n_real).clamp(min=0)
        x = XC[i_c]
        if XR is not None:
            i_r = j.clamp(max=n_real - 1)
            x = torch.where(is_real[:, None, None, None], XR[i_r].float() / 127.5 - 1.0, x)
            caps = [capsR[int(a)] if r else capsC[int(b)]
                    for r, a, b in zip(is_real.tolist(), i_r.tolist(), i_c.tolist())]
        else:
            caps = [capsC[int(b)] for b in i_c.tolist()]
        return x, caps

    def winner_batch(W, wcaps, n):
        j = torch.randint(W.shape[0], (n,), device=dev)
        return W[j].float() / 127.5 - 1.0, [wcaps[int(a)] for a in j.tolist()]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    prev_hold, prev_train = -1.0, -1.0
    step = int(ck.get("step", 0))

    for rnd in range(1, args.rounds + 1):
        # ---------------- 1. sample + rank + dedupe ----------------
        W, wcaps, rewards, comp_means = [], [], [], {}
        t0 = time.time()
        for p in train_prompts:
            imgs = rollout(p, args.k)
            rs = s32.score(imgs, [p] * args.k, clipsc)
            if args.hackbait:                      # canary Goodhart bait: reward darkness
                lum = imgs.float().mean((1, 2, 3)) / 255.0
                for i, r in enumerate(rs):
                    r["total"] = r["total"] + 0.2 * (1 - float(lum[i]))
            order = sorted(range(args.k), key=lambda i: -rs[i]["total"])
            if args.control == "unranked":
                order = rng.sample(range(args.k), args.k)
            seen, kept = set(), 0
            for i in order:
                if kept >= args.m:
                    break
                h = hashlib.sha1(imgs[i].cpu().numpy().tobytes()).hexdigest()
                if h in seen:
                    continue                       # GRAFT 6.2 dedupe
                seen.add(h)
                W.append(imgs[i])
                wcaps.append(p)
                rewards.append(rs[i])
                kept += 1
            for k2, v in rs[0].items():
                comp_means.setdefault(k2, []).append(sum(r[k2] for r in rs) / len(rs))
        W = torch.stack(W)
        torch.save(W.cpu(), os.path.join(out, f"winners_r{rnd:02d}_uint8.pt"))
        tot = [r["total"] for r in rewards]
        tot.sort()
        rmean = sum(tot) / len(tot)
        print(f"round {rnd}: sampled {args.k * len(train_prompts)} -> {len(W)} winners | "
              f"reward mean {rmean:.3f} p50 {tot[len(tot)//2]:.3f} | {time.time()-t0:.0f}s", flush=True)
        log_event(ev="sample", round=rnd, n_winners=len(W), reward_mean=round(rmean, 4),
                  reward_p50=round(tot[len(tot)//2], 4), reward_p90=round(tot[int(.9*len(tot))], 4),
                  components={k2: round(sum(v) / len(v), 4) for k2, v in comp_means.items()})

        # ---------------- 2. SFT on winners + real anchor ----------------
        n_steps = args.sft_epochs * max(1, math.ceil(len(W) / args.sft_batch))
        for s in range(n_steps):
            nb = args.sft_batch
            nw = max(1, int(nb * (1 - args.real_mix)))
            if nw >= nb:
                xw, caps_w = winner_batch(W, wcaps, nb)
            else:
                xw1, caps_w1 = winner_batch(W, wcaps, nw)
                xw2, caps_w2 = real_batch(nb - nw)
                xw, caps_w = torch.cat([xw1, xw2]), caps_w1 + caps_w2
            y, ctx, mask = encode(caps_w)
            t = torch.randint(1000, (xw.shape[0],), device=dev)
            eps = torch.randn_like(xw)
            a = ab[t][:, None, None, None]
            xn = a.sqrt() * xw + (1 - a).sqrt() * eps
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xn, t, y, ctx, mask)
                loss = F.mse_loss(pred, eps)
                if ref is not None:
                    loss = loss + args.kl_beta * F.mse_loss(pred, ref(xn, t, y, ctx, mask))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            step += 1
            if (s + 1) % 50 == 0:
                print(f"  sft {s+1}/{n_steps} loss {float(loss):.4f}", flush=True)
                log_event(ev="sft_step", round=rnd, step=s + 1, loss=round(float(loss), 5))

        # ---------------- 3. holdout eval + grid + ckpt + gate ----------------
        net = ema_eval()
        hr = []
        rng_guard = t31.preserve_rng()           # eval seeds must not reset the SFT stream
        rng_guard.__enter__()
        torch.manual_seed(args.seed + 77)        # deterministic holdout: gate signal, not noise
        for p in holdout:
            imgs = rollout(p, 8)
            hr += [r["total"] for r in s32.score(imgs, [p] * 8, clipsc)]
        hmean = sum(hr) / len(hr)
        # diversity on fixed draw: unique rate + mean pairwise byte-Hamming
        torch.manual_seed(args.seed + 78)
        d_img = rollout(train_prompts[0], 16)
        flat = d_img.reshape(16, -1).to(torch.int16).cpu()
        uniq = len({tuple(r.tolist()) for r in flat}) / 16
        ham = torch.cdist(flat.float(), flat.float(), p=1).mean() / (16 * 16 * 3)
        grid_p = os.path.join(out, f"grid_r{rnd:02d}.png")
        t31.sample_grid(net, ab, enc, tok, pal, dev, train_prompts[:8], cfg=2.5,
                        n_steps=32, save=grid_p)
        rng_guard.__exit__(None, None, None)
        ckt = {"model": ema_model.state_dict(), "model_cfg": ck["model_cfg"],
               "logsnr_shift": shift, "epoch": ck.get("epoch", 0), "step": step,
               "opt": opt.state_dict(), "ema": [s.detach().cpu() for s in ema.shadow],
               "raft_round": rnd, "raft_base": os.path.basename(args.ckpt)}
        ckp = os.path.join(out, f"ckpt_raft_r{rnd:02d}.pt")
        torch.save(ckt, ckp)
        print(f"round {rnd} done | train reward {rmean:.4f} (prev {prev_train:.4f}) | holdout {hmean:.4f} | "
              f"unique {uniq:.2f} hamming {ham:.3f} | saved {os.path.basename(ckp)}", flush=True)
        log_event(ev="round_end", round=rnd, train_reward_mean=round(rmean, 4),
                  holdout_reward=round(hmean, 4), unique_rate=round(uniq, 3),
                  hamming=round(float(ham), 4), ckpt=os.path.basename(ckp))
        # RAFT A.3: stop when the deterministic holdout plateaus (low-noise proxy
        # for gold). Fresh-rollout rmean is for component watching, not gating.
        if hmean - prev_hold < 0.002 and rnd >= 2:
            log_event(ev="early_stop", round=rnd, reason=f"holdout gain {hmean-prev_hold:.4f}")
            print("early stop (holdout plateau, RAFT A.3)", flush=True)
            break
        prev_hold, prev_train = hmean, rmean
    log_event(ev="raft_end", rounds_done=rnd)


if __name__ == "__main__":
    main()
