"""34_dpo.py - Diffusion-DPO on human best-of-8 tourney picks.

Loss (Eq. 14, Wallace et al., Diffusion Model Alignment Using Direct Preference
Optimization, arXiv:2311.12908v1):

  L = -log sigma( -beta * [ (MSE_w(theta) - MSE_w(ref)) - (MSE_l(theta) - MSE_l(ref)) ] )

  per pair: t ~ U(0,T) and the noise eps are SHARED by winner and loser,
  x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) eps (our shifted abar),
  MSE = per-image mean over pixels of ||eps - eps_model(x_t, t)||^2.

Matches the authors' released trainer (SalesforceAIResearch/DiffusionDPO
train.py, read 2026-12-03): mean (not summed) error, shared timesteps AND
shared noise for the pair ("make timesteps and noise same for pairs in DPO"),
scale = 0.5 * beta_dpo with beta_dpo 5000 (= 2500 here; ours 2000), and prompt
dropout kept on during DPO so the unconditional branch CFG relies on moves with
the conditional one. --independent-noise restores the old separate draws.

Pairs come from data/dpo_prefs.jsonl (written by the webui Tourney tab):
winner = images[pick], loser = every other candidate. Only rounds ranked
against --ckpt are used, and EVERY such round counts; rounds for other
checkpoints in the file are ignored. Exact-duplicate winner/loser pairs are
dropped (a pair that says "X beats X" is pure noise).

What tells you it worked (logged every --eval-every epochs):
  holdout acc   share of pairs from prompts the trainer NEVER saw where theta
                now favours your pick more than the base model did. 50% = it
                learned nothing transferable, higher = it learned your taste.
                Same fixed noise/timesteps every eval, so the curve is clean.
  real mse      denoising error on real corpus sprites vs the base model. If
                this climbs, DPO is damaging what the base model knew.
  bench reward  the automatic 32_score reward (secondary; it is not your taste).
ckpt_dpo_best.pt = the eval with the best holdout acc whose real mse stayed
within --max-real-drift of the base model.

Usage:  python scripts/34_dpo.py --ckpt runs/medium_v2/ckpt_ep15.pt --name taste_m2
        python scripts/34_dpo.py --smoke             # synthetic-pairs canary
"""
import argparse
import base64
import importlib.util
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
import torch.nn.functional as F

EVAL_T = (100, 250, 400, 550, 700, 850)     # fixed timesteps for every eval


def lm(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def b64_to_img(s):
    a = np.frombuffer(base64.b64decode(s), dtype=np.uint8).reshape(16, 16, 3).copy()
    return torch.from_numpy(a).permute(2, 0, 1)             # 3,16,16 uint8


def ckpt_key(path):
    """Checkpoint id as the webui writes it: runs/<run>/<file>, forward slashes.
    (Basenames alone collide - every run has a ckpt_ep09.pt.)"""
    p = path if os.path.isabs(path) else os.path.abspath(os.path.join(ROOT, path))
    return os.path.relpath(p, ROOT).replace("\\", "/")


def load_pairs(path, ckpt, fix_weight=4):
    """All rounds ranked against `ckpt` (DPO's theta/ref must BE that model).
    Returns winners, losers, prompt per pair, round id per pair."""
    want, rounds, others = ckpt_key(ckpt), [], set()
    for ln in open(path, encoding="utf-8"):
        try:
            d = json.loads(ln)
        except Exception:
            continue                                   # torn last line after a crash
        if ckpt_key(str(d.get("ckpt", ""))) == want:
            rounds.append(d)
        else:
            others.add(d.get("ckpt"))
    if not rounds:
        sys.exit(f"no rounds ranked against {want} (file has: {sorted(map(str, others))}) "
                 f"- rank it in the webui Tourney tab first")
    W, L, P, R, dup, nfix = [], [], [], [], 0, 0
    for r, d in enumerate(rounds):
        # a hand touch-up of the pick (webui "fix" editor) becomes the winner,
        # and the untouched pick joins the losers: that pair differs ONLY by the
        # flaw, so it is repeated fix_weight times to count for more.
        fixed = d.get("fixed")
        w = b64_to_img(fixed if fixed else d["images"][d["pick"]])
        for i, im in enumerate(d["images"]):
            is_fix = bool(fixed) and i == d["pick"]
            if i == d["pick"] and not fixed:
                continue
            lo = b64_to_img(im)
            if torch.equal(lo, w):
                dup += 1                               # identical sprite: no preference in it
                continue
            for _ in range(max(1, fix_weight) if is_fix else 1):
                W.append(w); L.append(lo); P.append(d["prompt"]); R.append(r)
            nfix += is_fix
    print(f"{len(rounds)} rounds ranked against {want} -> {len(W)} pairs "
          f"({dup} identical winner/loser pairs dropped; {nfix} touch-up pairs x{fix_weight})", flush=True)
    return torch.stack(W), torch.stack(L), P, R


def smoke_pairs():
    """Canary: real treasure-chest sprites as winners, noise/solid as losers."""
    X = torch.load(os.path.join(ROOT, "data", "sprites_all_uint8.pt"), map_location="cpu")
    caps = [json.loads(l)["caption"].lower() for l in open(os.path.join(ROOT, "data", "captions_full.jsonl"), encoding="utf-8")]
    idx = [i for i, c in enumerate(caps[:400000]) if c == "treasure chest"][:16]
    g = torch.Generator().manual_seed(7)
    W, L, P, R = [], [], [], []
    for r, i in enumerate(idx):
        w = X[i].to(torch.uint8)
        for k in range(3):
            lo = torch.randint(0, 256, (3, 16, 16), generator=g, dtype=torch.uint8) if k else \
                 torch.full((3, 16, 16), 200, dtype=torch.uint8)
            W.append(w); L.append(lo); P.append("treasure chest"); R.append(r)
    return torch.stack(W), torch.stack(L), P, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "medium_v2", "ckpt_ep15.pt"))
    ap.add_argument("--prefs", default=os.path.join(ROOT, "data", "dpo_prefs.jsonl"))
    ap.add_argument("--name", default="bench")
    ap.add_argument("--beta", type=float, default=2000.0, help="multiplies the mean-MSE margin (reference: 0.5*5000)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ema", type=float, default=0.99,
                    help="0.999 needs ~3000 steps to catch up; a DPO run is a few hundred")
    ap.add_argument("--holdout", type=float, default=0.15, help="share of PROMPTS never trained on")
    ap.add_argument("--fix-weight", type=int, default=4,
                    help="copies of each touch-up pair (hand-fixed pick vs the original pick)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-real-drift", type=float, default=0.03,
                    help="'best' must keep real-data MSE within this fraction of the base model")
    ap.add_argument("--independent-noise", action="store_true", help="separate eps for winner and loser")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="synthetic pairs canary, 10 epochs")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = min(args.epochs, 10)
    if args.seed == 0:
        args.seed = random.SystemRandom().randrange(1, 2**32)
        print(f"seed 0 -> random draw {args.seed}", flush=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    t13, t14, t04, t31 = (lm("m13", "13_model_crossattn.py"), lm("m14", "14_train_crossattn.py"),
                          lm("m04", "04_train.py"), lm("m31", "31_train.py"))
    s32 = lm("m32", "32_score.py")
    from transformers import AutoTokenizer, CLIPTextModel
    dev = torch.device(args.device)

    W, L, P, R = smoke_pairs() if args.smoke else load_pairs(args.prefs, args.ckpt, args.fix_weight)
    assert len(W) >= 8, f"need >=8 preference pairs, got {len(W)} - rank more prompts in the Tourney tab"
    W, L = W.to(dev).float() / 127.5 - 1.0, L.to(dev).float() / 127.5 - 1.0

    # ---- split by PROMPT: holdout prompts never get a gradient -------------
    prompts = sorted(set(P))
    order = prompts[:]
    random.Random(1234).shuffle(order)                 # same split every run
    n_hold = round(args.holdout * len(prompts)) if len(prompts) >= 8 else 0
    hold_prompts = set(order[:n_hold])
    is_hold = torch.tensor([p in hold_prompts for p in P])
    tr_idx, ho_idx = (~is_hold).nonzero().flatten(), is_hold.nonzero().flatten()
    print(f"{len(prompts)} prompts: {len(prompts) - n_hold} train ({len(tr_idx)} pairs) / "
          f"{n_hold} held out ({len(ho_idx)} pairs)", flush=True)
    if n_hold == 0:
        print("  (too few prompts for a holdout - accuracy below is on TRAIN pairs only)", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu")
    model = t13.UNetCrossAttn(**ck["model_cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    ref = t13.UNetCrossAttn(**ck["model_cfg"]).to(dev)
    ref.load_state_dict(ck["model"])
    ref.eval().requires_grad_(False)
    shift = float(ck.get("logsnr_shift", 2.77))
    ab = torch.cumprod(1 - t04.cosine_betas(1000).to(dev), dim=0)
    ab = torch.sigmoid(torch.logit(ab.clamp(1e-6, 1 - 1e-6)) + shift)
    tok = AutoTokenizer.from_pretrained(s32.MODEL_ID)
    enc = CLIPTextModel.from_pretrained(s32.MODEL_ID).to(dev).eval()
    clipsc = s32.ClipScore(dev)
    pal = torch.load(os.path.join(ROOT, "data", "palette_full.pt"), map_location=dev)["palette"].float().to(dev)
    ema = t14.t04.EMA(model, args.ema)
    ema_model = t13.UNetCrossAttn(**ck["model_cfg"]).to(dev).eval()

    def encode(caps):
        tx = tok(caps, padding="max_length", truncation=True, max_length=20, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = enc(**tx)
        return o.pooler_output.float(), o.last_hidden_state.float(), tx["attention_mask"].bool()

    def mse_per_img(net, x, t, y, ctx, mask, eps):
        # fp32 on purpose: the signal is a DIFFERENCE of two MSEs of order 1/beta
        # (5e-4); bf16 rounding noise in each MSE is about that size.
        return F.mse_loss(net(x, t, y, ctx, mask), eps, reduction="none").mean((1, 2, 3))

    # ---- real-corpus anchor: does DPO damage ordinary denoising? ------------
    Xr = torch.load(os.path.join(ROOT, "data", "sprites_all_uint8.pt"), map_location="cpu")
    g = torch.Generator().manual_seed(99)
    ridx = torch.randperm(len(Xr), generator=g)[:1024]
    rcaps_all = [json.loads(l)["caption"] for f in ("captions.jsonl", "captions_full.jsonl")
                 for l in open(os.path.join(ROOT, "data", f), encoding="utf-8")]
    real_x = Xr[ridx].to(dev).float() / 127.5 - 1.0
    real_caps = [rcaps_all[int(i)] for i in ridx]
    del Xr, rcaps_all
    real_t = torch.randint(1000, (1024,), generator=g).to(dev)
    real_eps = torch.randn(real_x.shape, generator=g).to(dev)

    @torch.no_grad()
    def real_mse(net):
        tot = 0.0
        for s in range(0, 1024, 256):
            sl = slice(s, s + 256)
            y, ctx, mask = encode(real_caps[sl])
            a = ab[real_t[sl]][:, None, None, None]
            xn = a.sqrt() * real_x[sl] + (1 - a).sqrt() * real_eps[sl]
            tot += mse_per_img(net, xn, real_t[sl], y, ctx, mask, real_eps[sl]).sum().item()
        return tot / 1024

    @torch.no_grad()
    def pair_eval(net, idx):
        """Per-pair margin (+ = net favours the winner more than ref does),
        averaged over EVAL_T with noise that is identical on every call."""
        if len(idx) == 0:
            return torch.zeros(0)
        gen = torch.Generator(device=dev).manual_seed(4242)
        out = torch.zeros(len(idx))
        for s in range(0, len(idx), 64):
            j = idx[s:s + 64].to(dev)
            B = j.numel()
            y, ctx, mask = encode([P[int(i)] for i in j])
            y2, c2, m2 = torch.cat([y, y]), torch.cat([ctx, ctx]), torch.cat([mask, mask])
            for tv in EVAL_T:
                e = torch.randn(W[j].shape, generator=gen, device=dev)
                a = ab[tv]
                x2 = torch.cat([a.sqrt() * W[j] + (1 - a).sqrt() * e, a.sqrt() * L[j] + (1 - a).sqrt() * e])
                t2 = torch.full((2 * B,), tv, device=dev, dtype=torch.long)
                d = mse_per_img(net, x2, t2, y2, c2, m2, torch.cat([e, e])) - \
                    mse_per_img(ref, x2, t2, y2, c2, m2, torch.cat([e, e]))
                out[s:s + B] += (d[B:] - d[:B]).cpu()
        return out / len(EVAL_T)

    out = os.path.join(ROOT, "runs", f"dpo_{args.name}")
    os.makedirs(out, exist_ok=True)

    def log_event(**kw):
        kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(os.path.join(out, "run_log.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(kw, ensure_ascii=False) + "\n")

    base_real = real_mse(ref)
    n, step = len(tr_idx), 0
    steps_per_epoch = (n + args.batch - 1) // args.batch
    total_steps = args.epochs * steps_per_epoch
    warm = max(1, int(0.05 * total_steps))
    print(f"{steps_per_epoch} steps/epoch, {total_steps} total | base real mse {base_real:.5f}", flush=True)
    log_event(ev="dpo_start", base=ckpt_key(args.ckpt), n_pairs=len(W), n_train_pairs=n,
              n_holdout_pairs=len(ho_idx), holdout_prompts=sorted(hold_prompts),
              n_prompts=len(prompts), beta=args.beta, lr=args.lr, epochs=args.epochs,
              batch=args.batch, ema=args.ema, shared_noise=not args.independent_noise,
              base_real_mse=round(base_real, 6), seed=args.seed, smoke=args.smoke,
              cmd=" ".join(sys.argv))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    ev_idx = ho_idx if n_hold else tr_idx
    grid_prompts = (sorted(hold_prompts) + [p for p in prompts if p not in hold_prompts])[:8]
    bench_prompts = (sorted(hold_prompts) + [p for p in prompts if p not in hold_prompts])[:24]
    best = (-1.0, 0)

    for ep in range(1, args.epochs + 1):
        perm = tr_idx[torch.randperm(n)]
        margins, losses = [], []
        for s in range(0, n, args.batch):
            j = perm[s:s + args.batch].to(dev)
            B = j.numel()
            for gp in opt.param_groups:
                gp["lr"] = args.lr * min(1.0, (step + 1) / warm)
            t = torch.randint(1000, (B,), device=dev)                 # t SHARED by w and l
            ew = torch.randn_like(W[j])
            el = torch.randn_like(L[j]) if args.independent_noise else ew
            a = ab[t][:, None, None, None]
            xw, xl = a.sqrt() * W[j] + (1 - a).sqrt() * ew, a.sqrt() * L[j] + (1 - a).sqrt() * el
            yc, ctxc, maskc = encode([P[int(i)] for i in j])
            yc, ctxc, maskc = t14.drop_context(yc, ctxc, maskc, B, dev)   # same 10% as base training
            yw = torch.cat([yc, yc]); ctxw = torch.cat([ctxc, ctxc]); mw = torch.cat([maskc, maskc])
            xwl, ewl = torch.cat([xw, xl]), torch.cat([ew, el])
            m_th = mse_per_img(model, xwl, t.repeat(2), yw, ctxw, mw, ewl)
            with torch.no_grad():
                m_rf = mse_per_img(ref, xwl, t.repeat(2), yw, ctxw, mw, ewl)
            diff = m_th - m_rf                                        # signed likelihood gap
            margin = diff[:B] - diff[B:]                              # want winner gap < loser gap
            loss = -F.logsigmoid(-args.beta * margin).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            step += 1
            margins.append(-float(margin.mean()))                     # + = model prefers winner
            losses.append(float(loss))
            if step % 10 == 0:
                log_event(ev="step", epoch=ep, step=step, loss=round(sum(losses) / len(losses), 4),
                          margin=round(sum(margins) / len(margins), 5))
        print(f"ep {ep:3d}/{args.epochs} | loss {sum(losses)/len(losses):.4f} | "
              f"train margin {sum(margins)/len(margins):+.5f}", flush=True)
        if ep % args.eval_every == 0 or ep == args.epochs:
            # evals reseed the global RNG (bench + grid); the guard keeps the
            # training stream from replaying after each eval
            with t31.preserve_rng():
                for p_, s_ in zip(ema_model.parameters(), ema.shadow):
                    p_.data.copy_(s_)
                ema_model.eval()
                pm = pair_eval(ema_model, ev_idx)
                acc = float((pm > 0).float().mean())
                rnd = {}
                for k, i in enumerate(ev_idx.tolist()):
                    rnd.setdefault(R[i], []).append(float(pm[k]))
                racc = sum(1 for v in rnd.values() if sum(v) > 0) / max(1, len(rnd))
                rm = real_mse(ema_model)
                drift = rm / base_real - 1
                rs = []
                for p in bench_prompts:
                    y, ctx, mask = encode([p])
                    torch.manual_seed(7)
                    x = t14.ddim_sample_ctx(ema_model, ab, y.expand(4, -1), ctx.expand(4, -1, -1),
                                            mask.expand(4, -1), 1.5, dev, 32)
                    u8 = ((x + 1) * 127.5).clamp(0, 255)
                    flat = u8.permute(0, 2, 3, 1).reshape(-1, 3)
                    u8 = pal[torch.cdist(flat, pal).argmin(1)].view(4, 16, 16, 3).permute(0, 3, 1, 2).round().to(torch.uint8)
                    rs += [r["total"] for r in s32.score(u8, [p] * 4, clipsc)]
                t31.sample_grid(ema_model, ab, enc, tok, pal, dev, grid_prompts, cfg=2.5,
                                n_steps=32, save=os.path.join(out, f"grid_ep{ep:03d}.png"))
                tag = "holdout" if n_hold else "train"
                print(f"  {tag} acc {acc:.3f} (rounds {racc:.3f}, margin {float(pm.mean()):+.5f}) | "
                      f"real mse {rm:.5f} ({drift:+.2%} vs base) | bench reward {sum(rs)/len(rs):.4f}",
                      flush=True)
                ckd = {"model": ema_model.state_dict(), "model_cfg": ck["model_cfg"],
                       "logsnr_shift": shift, "epoch": ep, "step": step, "dpo_beta": args.beta,
                       "dpo_base": ckpt_key(args.ckpt), "dpo_holdout_acc": acc, "dpo_real_drift": drift}
                torch.save(ckd, os.path.join(out, f"ckpt_dpo_e{ep:03d}.pt"))
                is_best = drift <= args.max_real_drift and acc > best[0]
                if is_best:
                    best = (acc, ep)
                    torch.save(ckd, os.path.join(out, "ckpt_dpo_best.pt"))
                log_event(ev="epoch_end", epoch=ep, loss=round(sum(losses) / len(losses), 4),
                          margin=round(sum(margins) / len(margins), 5), eval_set=tag,
                          pair_acc=round(acc, 4), round_acc=round(racc, 4),
                          eval_margin=round(float(pm.mean()), 6), real_mse=round(rm, 6),
                          real_drift=round(drift, 5), bench_reward=round(sum(rs) / len(rs), 4),
                          best=is_best)
    print(f"best: epoch {best[1]} ({'holdout' if n_hold else 'train'} acc {best[0]:.3f}) -> ckpt_dpo_best.pt"
          if best[1] else "no eval stayed within --max-real-drift; no best checkpoint written", flush=True)
    log_event(ev="dpo_end", epochs_done=ep, best_epoch=best[1], best_acc=round(best[0], 4))


if __name__ == "__main__":
    main()
