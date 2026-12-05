"""Show N random sprites from the merged azygod corpus, with their captions.

One sprite per row with the FULL caption beside it - a grid with short
captions overlaps and makes captions look attached to the wrong image.

    python scripts/29_show_azygod.py --n 20
"""
import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=str(ROOT / "runs" / "azygod_random20.png"))
args = ap.parse_args()

X = torch.load(ROOT / "data" / "azygod_uint8.pt", map_location="cpu")
caps = [json.loads(l) for l in open(ROOT / "data" / "captions_azygod.jsonl", encoding="utf-8")]
assert len(X) == len(caps), "sprite/caption mismatch"
random.seed(args.seed)
idx = random.sample(range(len(X)), args.n)

ZOOM, PAD = 6, 4
cell = 16 * ZOOM
rowh = cell + 22
sheet = Image.new("RGB", (1200, rowh * args.n + PAD), "black")
d = ImageDraw.Draw(sheet)
for k, i in enumerate(idx):
    y = PAD + k * rowh
    sheet.paste(Image.fromarray(X[i].permute(1, 2, 0).numpy()).resize((cell, cell), Image.NEAREST), (PAD, y))
    d.text((PAD + cell + 10, y + cell // 2 - 5), f"[{i}] " + caps[i]["caption"], fill="yellow")
sheet.save(args.out)
print(f"saved {args.out} ({args.n} random of {len(X)})")
