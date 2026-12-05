"""Check the ONNX export against PyTorch: tokenizer, text encoder, denoiser, full sampling.

    python scripts/41_verify_onnx.py                 # every exported model
    python scripts/41_verify_onnx.py --models small

Exit code 1 if any check fails.
"""
import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "release" / "onnx"
sys.path.insert(0, str(ROOT / "release"))
import pixelart_onnx as po  # noqa: E402

FAILS = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EDGE = ["", " ", "a", "RED Dragon  egg", "knight's sword", "it's 'tis don't we'll I'd they've I'm",
        "sword+1, shield (broken)!!", "café crème", "naïve façade", "日本語 の 剣", "emoji 🔥 sword",
        "x" * 80, "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty twenty-one", "health potion #3", "50% off",
        "under_score", "tab\tseparated\nlines", "32x32 pixel-art", "$100 gold coin", "...", "a.b,c;d",
        "x² + ½", "İstanbul ǅ", "ﬁre sword"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None, help="comma list; default all in config.json")
    ap.add_argument("--captions", type=int, default=20000)
    a = ap.parse_args()
    cfg = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    names = a.models.split(",") if a.models else list(cfg["models"])

    from transformers import AutoTokenizer, CLIPTextModel
    hf_tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    enc = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").eval()

    # ---- 1. tokenizer ------------------------------------------------------
    tok = po.ClipTokenizer(OUT / cfg["merges"])
    vocab = hf_tok.get_vocab()
    check("tokenizer vocabulary", tok.ids == vocab, f"{len(tok.ids)} entries rebuilt from the merge list")
    caps = []
    with open(ROOT / "data" / "captions_full.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            caps.append(d.get("caption") or d.get("text") or next(v for v in d.values() if isinstance(v, str)))
    random.Random(0).shuffle(caps)
    texts = EDGE + caps[:a.captions]
    ref = hf_tok(texts, padding="max_length", truncation=True, max_length=20, return_tensors="np")
    bad = []
    for i, t in enumerate(texts):
        ids, mask = tok(t)
        if not (np.array_equal(ids[0], ref["input_ids"][i]) and np.array_equal(mask[0], ref["attention_mask"][i])):
            bad.append(t)
    check("tokenizer ids", not bad, f"{len(texts) - len(bad)}/{len(texts)} prompts identical"
          + (f"; first mismatch {bad[0]!r}" if bad else ""))

    # ---- 2. text encoder ---------------------------------------------------
    pa = po.PixelArt(OUT, names[0])
    prompts = ["red dragon egg", "castle", "a tiny green slime with a crown", "health potion", ""]
    def cos(u, v):
        return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

    worst_p = worst_h = 1.0
    for p in prompts:
        t = hf_tok([p], padding="max_length", truncation=True, max_length=20, return_tensors="pt")
        with torch.no_grad():
            o = enc(**t)
        pooled, hidden, m = pa.encode(p)
        k = int(m.sum())                     # padding positions are masked out of the denoiser's attention
        worst_p = min(worst_p, cos(pooled[0], o.pooler_output.numpy()[0]))
        worst_h = min(worst_h, *(cos(hidden[0, i], o.last_hidden_state.numpy()[0, i]) for i in range(k)))
    check("text encoder", worst_p > 0.998 and worst_h > 0.998,
          f"cosine to full-precision CLIP: pooled >= {worst_p:.5f}, every token state >= {worst_h:.5f} "
          f"(8-bit weight storage)")

    # ---- 3 + 4. denoiser and full sampling, per model ---------------------
    m13 = _load("m13", "13_model_crossattn.py")
    t14 = _load("t14", "14_train_crossattn.py")
    for name in names:
        pa = po.PixelArt(OUT, name)
        ck = torch.load(ROOT / "final" / f"{name}.pt", map_location="cpu", weights_only=False)
        net = m13.UNetCrossAttn(**ck["model_cfg"]).eval()
        net.load_state_dict(ck["model"])
        g = torch.Generator().manual_seed(1)
        x = torch.randn(3, 3, 16, 16, generator=g)
        tt = torch.tensor([999, 500, 3])
        y, ctx, mask = pa.encode("red dragon egg")
        y, ctx, mask = (np.repeat(v, 3, 0) for v in (y, ctx, mask))
        with torch.no_grad():
            ref_eps = net(x, tt, torch.from_numpy(y), torch.from_numpy(ctx), torch.from_numpy(mask)).numpy()
        got = pa.unet.run(["eps"], {"x": x.numpy(), "t": tt.numpy(), "y": y, "ctx": ctx, "mask": mask})[0]
        d = float(np.abs(got - ref_eps).max())
        # the same float16-rounded weights in PyTorch: this isolates export errors from rounding
        net16 = m13.UNetCrossAttn(**ck["model_cfg"]).eval()
        net16.load_state_dict({k: (v.half().float() if v.is_floating_point() and v.numel() >= 64
                                   else v) for k, v in ck["model"].items()})
        with torch.no_grad():
            ref16 = net16(x, tt, torch.from_numpy(y), torch.from_numpy(ctx), torch.from_numpy(mask)).numpy()
        d16 = float(np.abs(got - ref16).max())
        check(f"{name} denoiser export", d16 < 2e-3,
              f"max abs diff {d16:.6f} vs PyTorch with the same float16-rounded weights")
        check(f"{name} denoiser rounding", d < 0.05,
              f"max abs diff {d:.5f}, mean {float(np.abs(got - ref_eps).mean()):.5f} vs full-precision PyTorch "
              f"(eps is ~N(0,1))")

        # same starting noise through the PyTorch sampler and the NumPy one
        abar = torch.from_numpy(po.alphas_cumprod(1000, cfg["logsnr_shift"])).float()
        pal = torch.from_numpy(pa.palette.astype(np.float32))
        same = total = 0
        diffs = []
        for p in ["red dragon", "castle", "blue potion", "knight with sword"]:
            t = hf_tok([p], padding="max_length", truncation=True, max_length=20, return_tensors="pt")
            with torch.no_grad():
                o = enc(**t)
            n = 4
            torch.manual_seed(7)
            noise = torch.randn(n, 3, 16, 16)
            torch.manual_seed(7)             # ddim_sample_ctx draws the same noise first
            with torch.no_grad():
                xt = t14.ddim_sample_ctx(net, abar, o.pooler_output.expand(n, -1),
                                         o.last_hidden_state.expand(n, -1, -1),
                                         t["attention_mask"].bool().expand(n, -1), 1.5, "cpu", 32)
            u8 = ((xt + 1) * 127.5).clamp(0, 255).permute(0, 2, 3, 1).reshape(-1, 3)
            ref_img = pal[torch.cdist(u8, pal).argmin(1)].view(n, 16, 16, 3).numpy().astype(np.uint8)
            got_img = pa.sample(p, n, 32, 1.5, noise=noise.numpy())
            same += int((ref_img == got_img).all(-1).sum())
            total += n * 256
            diffs.append(np.abs(ref_img.astype(np.float32) - got_img.astype(np.float32)).mean())
        mad = float(np.mean(diffs))
        check(f"{name} full sampling", same / total > 0.60 and mad < 3.0,
              f"{same / total:.1%} of pixels identical to full-precision PyTorch after 32 steps; "
              f"mean colour difference {mad:.2f} of 255")

    print("\nALL CHECKS PASSED" if not FAILS else f"\nFAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
