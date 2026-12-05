"""Stage 5: type a prompt, get pixel art. Loads a trained checkpoint.

    python scripts/05_sample.py --ckpt runs/v1/ckpt_030000.pt --prompt "a pixel art of a castle"
    python scripts/05_sample.py --ckpt ... --prompt "a pixel art of a castle" --sweep

Stage A is class-conditional, so your prompt is matched to the nearest class
keyword (the MUST_HAVE table in 02_class_table.py). --sweep renders the same
prompt at CFG 1.0-6.0 side by side: watch the object sharpen and the colors
burn as guidance rises. That single picture explains CFG better than any blog.
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prompt_to_class(prompt, classes, must_have):
    """Extract the object keyword from a natural prompt and map it to a class."""
    kw = re.sub(r"^(a|an|the)?\s*(pixel\s*art|image|picture|drawing)\s*of\s+(a|an|the)?\s*", "",
                prompt.strip().lower())
    kw = kw.strip(" .!")
    if kw in classes:
        return classes.index(kw), kw
    if kw in must_have and must_have[kw] in classes:
        return classes.index(must_have[kw]), kw
    return None, kw


def to_pil(x_row):
    """[-1,1] tensor [3,16,16] -> PIL image. Shared with 10_sample_text.py."""
    return Image.fromarray(((x_row.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy())


def tile(rows, labels, out_path):
    Z = 6
    sheet = Image.new("RGB", (16 * Z * len(rows[0]) + 130, 16 * Z * len(rows)), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for r, (row, label) in enumerate(zip(rows, labels)):
        d.text((4, r * 16 * Z + 8), label, fill=(255, 255, 0))
        for c, img in enumerate(row):
            sheet.paste(img.resize((16 * Z, 16 * Z), Image.NEAREST), (130 + c * 16 * Z, r * 16 * Z))
    sheet.save(out_path)
    print(f"saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--sweep", action="store_true", help="CFG 1.0-6.0 instead of --n samples")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t04 = load_module("t04", "04_train.py")          # for ddim_sample + cosine_betas
    t02 = load_module("t02", "02_class_table.py")    # for the MUST_HAVE table
    m03 = load_module("m03", "03_model.py")

    classes = json.load(open(ROOT / "data" / "classes.json", encoding="utf-8"))
    idx, kw = prompt_to_class(args.prompt, classes, t02.MUST_HAVE)
    if idx is None:
        print(f"'{kw}' is not a class. Closest matches: "
              f"{[c for c in classes if kw[:4] in c][:8]}")
        return
    print(f"prompt '{args.prompt}' -> class {idx} ('{classes[idx]}')")

    device = torch.device(args.device)
    model = m03.UNet(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    model.eval()
    abar = torch.cumprod(1 - t04.cosine_betas(1000).to(device), dim=0)
    torch.manual_seed(args.seed)

    if args.sweep:
        cfgs = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
        row = []
        for cfg in cfgs:                                # one CFG per column
            yi = torch.full((1,), idx, device=device, dtype=torch.long)
            xi = t04.ddim_sample(model, abar, yi, cfg, device)
            row.append(Image.fromarray(((xi[0].clamp(-1, 1) + 1) * 127.5).byte()
                                       .permute(1, 2, 0).cpu().numpy()))
        rows, labels = [row], [f"{kw} | CFG 1.0 -> 6.0"]
    else:
        y = torch.full((args.n,), idx, device=device, dtype=torch.long)
        x = t04.ddim_sample(model, abar, y, args.cfg, device)
        imgs = [Image.fromarray(((x[i].clamp(-1, 1) + 1) * 127.5).byte()
                                .permute(1, 2, 0).cpu().numpy()) for i in range(args.n)]
        rows, labels = [[i for i in imgs]], [f"{kw} | CFG {args.cfg}"]

    out = ROOT / "runs" / Path(args.ckpt).parent.name / f"prompt_{kw.replace(' ', '_')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    tile(rows, labels, out)


if __name__ == "__main__":
    main()
