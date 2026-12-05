"""Stage C sampler: type prompts, and run the attribute-binding test.

    python scripts/15_sample_crossattn.py --ckpt runs/c1/ckpt_030000.pt --prompt "a red castle"
    python scripts/15_sample_crossattn.py --ckpt runs/c1/ckpt_030000.pt --binding

--binding is the experiment Stage B failed: four prompts where the COLOR must
land on the OBJECT (red castle vs blue castle vs red potion vs blue potion).
A pooled vector blends "red" and "castle" into one point, so Stage B tends
to ignore the color or smear it; cross-attention can route each token to the
right pixels. Same prompts, same seed, same CFG through 10_sample_text.py
--binding gives the b1 comparison grid.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

import argparse
import importlib.util

import torch


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


BINDING = ["a red castle", "a blue castle", "a red potion", "a blue potion"]
# The test a single pooled vector CANNOT pass: two objects, two attributes.
# One blended point can't say which color goes where - only token-level
# attention can. If a model ignores word order, the colors swap between rows.
SWAP = ["a red sword and a blue shield", "a blue sword and a red shield"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt")
    ap.add_argument("--binding", action="store_true", help="the 4-prompt color-binding test")
    ap.add_argument("--swap", action="store_true", help="the two-object attribute-swap test")
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ddim-steps", type=int, default=32)
    ap.add_argument("--eps-scale", type=float, default=1.0)
    ap.add_argument("--palette-snap", default=None,
                    help="snap final pixels to nearest color in this palette .pt (from 24_palette.py)")
    args = ap.parse_args()

    t04 = load_module("t04", "04_train.py")
    t05 = load_module("t05", "05_sample.py")
    t14 = load_module("t14", "14_train_crossattn.py")
    m13 = load_module("m13", "13_model_crossattn.py")

    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=device)
    model = m13.UNetCrossAttn(**(ck.get("model_cfg") or {})).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    abar = torch.cumprod(1 - t04.cosine_betas(1000).to(device), dim=0)
    shift = float(ck.get("logsnr_shift", 0.0))  # follow the schedule the model was trained on
    if shift:
        abar = torch.sigmoid(torch.logit(abar.clamp(1e-6, 1 - 1e-6)) + shift)

    from transformers import AutoTokenizer, CLIPTextModel
    mid = "openai/clip-vit-base-patch32"
    tokenizer = AutoTokenizer.from_pretrained(mid)
    encoder = CLIPTextModel.from_pretrained(mid).to(device).eval()

    def encode(text):
        """Both conditioning paths, live: pooled vector + token sequence."""
        with torch.no_grad():
            tok = tokenizer([text], padding="max_length", truncation=True, max_length=20,
                            return_tensors="pt").to(device)
            out = encoder(**tok)
            return out.pooler_output.float(), out.last_hidden_state.float(), \
                tok["attention_mask"].bool()

    prompts = SWAP if args.swap else (BINDING if args.binding else [args.prompt])
    if len(prompts) == 1 and not args.prompt:
        ap.error("--prompt is required unless --binding/--swap")

    pal = None
    if args.palette_snap:
        pal = torch.load(args.palette_snap, map_location="cpu")["palette"].float().to(device)

    def snap(x):
        """Map every pixel to the nearest palette color. Pixel art is quantized;
        off-palette colors are the speckle."""
        u8 = ((x + 1) * 127.5).clamp(0, 255)
        b = u8.shape[0]
        flat = u8.permute(0, 2, 3, 1).reshape(-1, 3)
        idx = torch.cdist(flat, pal).argmin(1)
        out = pal[idx].view(b, 16, 16, 3).permute(0, 3, 1, 2)
        return out / 127.5 - 1.0

    torch.manual_seed(args.seed)
    rows, labels = [], []
    for p in prompts:
        y, ctx, mask = encode(p)
        x = t14.ddim_sample_ctx(model, abar, y.expand(args.n, -1),
                                ctx.expand(args.n, -1, -1), mask.expand(args.n, -1),
                                args.cfg, device, args.ddim_steps, args.eps_scale)
        if pal is not None:
            x = snap(x)
        rows.append([t05.to_pil(x[i]) for i in range(args.n)])
        labels.append(p)
    name = "prompt_swap.png" if args.swap else (
        "prompt_binding.png" if args.binding else "prompt_crossattn_out.png")
    out = Path(args.ckpt).parent / name
    t05.tile(rows, labels, out)


if __name__ == "__main__":
    main()
