"""32_score.py - deterministic reward for 16x16 pixel sprites (RAFT scorer, v1).

Design: docs/research/raft.md sec.5 contract. Components, each 0..1, capped weights:

  clip  0.55   CLIP cosine(image, prompt). Weak at 16px (nearest-upsample is OOD
               for ViT-B/32, raft.md sec.4.7) so it gets < half the weight.
  fill  0.20   non-background area ratio vs the corpus band. Measured corpus
               fill p05/p50/p95 = 0.36/0.62/0.79 -> triangle peaked at 0.62,
               zero outside [0.25, 0.90]. Blocks the "small solid blob" hack.
  bg    0.15   object occupancy of the border ring vs corpus band (ring-nonbg
               p50 0.20, triangle centered 0.20 halfwidth 0.35). Noise (ring
               fully occupied) and solid bg both score 0.43 or less.
  sym   0.10   luma mirror symmetry; corpus pixel asym p95 0.26 -> zero there.
               (Noise scores ~0 because random pixels are maximally asymmetric.)

Deliberate deviation from the doc contract: no palette term - winners are
palette-snapped before scoring, so it would be constant and adds nothing to a
ranking. All components are logged per image; a component taking over stays
visible (raft.md sec.4 mitigation table).

Usage (bench):
  python scripts/32_score.py "wooden chest" --ckpt runs/small/ckpt_ep09.pt -n 8
"""
import argparse
import importlib.util
import os

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ID = "openai/clip-vit-base-patch32"
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
BG = torch.tensor([128, 128, 128]).view(1, 3, 1, 1)
W = dict(clip=0.55, fill=0.20, bg=0.15, sym=0.10)


class ClipScore:
    """Full CLIP (text+vision towers) for the cosine term."""

    def __init__(self, device):
        from transformers import AutoTokenizer, CLIPModel
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval().to(torch.bfloat16)

    @torch.no_grad()
    def __call__(self, imgs_u8, prompts):
        """imgs_u8: [B,3,16,16] uint8 on device; prompts: B strings -> cosines float[B]."""
        x = F.interpolate(imgs_u8.float() / 255.0, size=224, mode="nearest")
        x = ((x - CLIP_MEAN.to(self.device)) / CLIP_STD.to(self.device)).to(torch.bfloat16)
        ti = self.tok(prompts, padding="max_length", truncation=True, max_length=20,
                      return_tensors="pt").to(self.device)
        tp = self.model.text_projection
        vp = self.model.visual_projection
        tp = tp.weight.t() if isinstance(tp, torch.nn.Parameter) else tp
        vp = vp.weight.t() if isinstance(vp, torch.nn.Parameter) else vp
        tm = self.model.text_model(**ti).pooler_output
        vm = self.model.vision_model(pixel_values=x).pooler_output
        ft = F.normalize((tm @ tp).float(), dim=-1) if isinstance(tp, torch.Tensor) else F.normalize(tp(tm).float(), dim=-1)
        fi = F.normalize((vm @ vp).float(), dim=-1) if isinstance(vp, torch.Tensor) else F.normalize(vp(vm).float(), dim=-1)
        cos = (fi * ft).sum(-1)
        return ((cos - 0.10) / 0.30).clamp(0, 1), cos  # scaled term + raw cosine


def score(imgs_u8, prompts, clip: ClipScore):
    """imgs_u8 [B,3,16,16] uint8 (palette-snapped) on device -> list of dicts."""
    imgs_u8 = imgs_u8.to(clip.device)
    dev = clip.device
    x = imgs_u8.float()
    nonbg = (x - BG.to(dev)).abs().sum(1) > 30                       # [B,16,16]
    fill = nonbg.float().mean((1, 2))
    fill_s = (1 - (fill - 0.62).abs() / 0.28).clamp(0, 1)
    ring = torch.cat([nonbg[:, 0, :], nonbg[:, -1, :], nonbg[:, :, 0], nonbg[:, :, -1]], 1)
    bg_s = (1 - (ring.float().mean(1) - 0.20).abs() / 0.35).clamp(0, 1)
    lum = x.mean(1) / 255.0                                          # luma mirror asym (corpus p95 0.26)
    asym = (lum - lum.flip(2)).abs().mean((1, 2))
    sym_s = (1 - asym / 0.26).clamp(0, 1)
    clip_s, raw = clip(imgs_u8, prompts)
    out = []
    for i in range(len(prompts)):
        comp = dict(clip=float(clip_s[i]), fill=float(fill_s[i]),
                    bg=float(bg_s[i]), sym=float(sym_s[i]))
        total = sum(W[k] * comp[k] for k in W)
        out.append(dict(total=round(total, 4), raw_cos=round(float(raw[i]), 4),
                        fill_raw=round(float(fill[i]), 3), **{k: round(v, 3) for k, v in comp.items()}))
    return out


def _lm(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fname))
    m = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@torch.no_grad()
def _bench(args):
    dev = torch.device(args.device)
    t13, t14, t04 = _lm("m13", "13_model_crossattn.py"), _lm("m14", "14_train_crossattn.py"), _lm("m04", "04_train.py")
    from transformers import AutoTokenizer, CLIPTextModel
    ck = torch.load(args.ckpt, map_location=dev)
    model = t13.UNetCrossAttn(**(ck.get("model_cfg") or {}))
    model.load_state_dict(ck["model"])
    model = model.to(dev).eval()
    shift = float(ck.get("logsnr_shift", 2.77))
    ab = torch.cumprod(1 - t04.cosine_betas(1000).to(dev), dim=0)
    ab = torch.sigmoid(torch.logit(ab.clamp(1e-6, 1 - 1e-6)) + shift)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    enc = CLIPTextModel.from_pretrained(MODEL_ID).to(dev).eval()
    pal = torch.load(os.path.join(ROOT, "data", "palette_full.pt"), map_location=dev)["palette"].float().to(dev)
    cs = ClipScore(dev)

    def gen(prompt, n, seed):
        tx = tok([prompt], padding="max_length", truncation=True, max_length=20, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = enc(**tx)
        y, ctx, mask = o.pooler_output.float(), o.last_hidden_state.float(), tx["attention_mask"].bool()
        torch.manual_seed(seed)
        x = t14.ddim_sample_ctx(model, ab, y.expand(n, -1), ctx.expand(n, -1, -1),
                                mask.expand(n, -1), args.cfg, dev, args.steps)
        u8 = ((x + 1) * 127.5).clamp(0, 255)
        flat = u8.permute(0, 2, 3, 1).reshape(-1, 3)
        u8 = pal[torch.cdist(flat, pal).argmin(1)].view(n, 16, 16, 3).permute(0, 3, 1, 2)
        return u8.round().clamp(0, 255).to(torch.uint8)

    rows = []
    if args.corpus:                                             # positive control: real data
        X = torch.load(os.path.join(ROOT, "data", "sprites_all_uint8.pt"), map_location=dev)
        import json
        caps = [json.loads(l)["caption"] for l in open(os.path.join(ROOT, "data", "captions_full.jsonl"), encoding="utf-8")]
        idx = torch.randint(len(caps), (args.corpus,))
        rows.append(("CORPUS", X[idx], [caps[int(i)] for i in idx]))
    n = args.n
    rows.append((f"model {args.ckpt.split('/')[-1]}", gen(args.prompt, n, 7), [args.prompt] * n))
    g = torch.Generator(device="cpu").manual_seed(7)
    rows.append(("GARBAGE noise", torch.randint(0, 256, (4, 3, 16, 16, ), generator=g).to(dev),
                 [args.prompt] * 4))
    rows.append(("GARBAGE solid", torch.full((2, 3, 16, 16), 128, dtype=torch.uint8, device=dev),
                 [args.prompt] * 2))
    rows.append((f"wrong prompt (cat for '{args.prompt}')", gen("cat", 4, 7), [args.prompt] * 4))

    big = Image.new("RGB", (max(len(r[1]) for r in rows) * 42, len(rows) * 52 + 8), "black")
    d = ImageDraw.Draw(big)
    print(f"prompt: {args.prompt!r}   weights {W}")
    for ri, (tag, imgs, caps) in enumerate(rows):
        rs = score(imgs, caps, cs)
        means = {k: round(sum(x[k] for x in rs) / len(rs), 3) for k in ("total", "clip", "fill", "bg", "sym")}
        print(f"{tag:42s} n={len(imgs):2d} " + "  ".join(f"{k}={v}" for k, v in means.items()))
        d.text((2, ri * 52 + 20), tag[:34], fill="yellow")
        for i, (img, r) in enumerate(zip(imgs, rs)):
            a = ((img.float() - 127.5) / 127.5).clamp(-1, 1)
            im = Image.fromarray(((a + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()).resize((36, 36), Image.NEAREST)
            big.paste(im, (60 + i * 42, ri * 52 + 8))
            d.text((60 + i * 42, ri * 52 + 44), f"{r['total']:.2f}", fill="lime")
    outp = os.path.join(ROOT, "tests", "score_bench.png")
    big.save(outp)
    print("saved", outp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "small", "ckpt_ep09.pt"))
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--corpus", type=int, default=8, help="real-data positive control (0=off)")
    ap.add_argument("--cfg", type=float, default=1.5)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    _bench(ap.parse_args())
