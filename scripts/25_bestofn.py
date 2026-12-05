"""Best-of-N helper: turn a sampler strip into an indexed contact sheet,
then crop the chosen tiles side by side.

    python scripts/25_bestofn.py --strip runs/g1/axe_best32.png --sheet
    python scripts/25_bestofn.py --strip runs/g1/axe_best32.png --pick 4,11 --out axe_best.png

The sampler lays out tiles as: [label 130px][tile 96px] x N. We split on that.
"""
import argparse
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--strip", required=True)
ap.add_argument("--sheet", action="store_true", help="write <strip>_sheet.png with tile indices")
ap.add_argument("--pick", default=None, help="comma-separated tile indices to crop side by side")
ap.add_argument("--out", default=None)
args = ap.parse_args()

LABEL_W, TILE = 130, 96
strip = Image.open(args.strip)
n = (strip.width - LABEL_W) // TILE
tiles = [strip.crop((LABEL_W + i * TILE, 0, LABEL_W + (i + 1) * TILE, TILE)) for i in range(n)]

if args.sheet:
    cols = 8
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TILE, rows * (TILE + 16)), "black")
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(tiles):
        x, y = (i % cols) * TILE, (i // cols) * (TILE + 16)
        sheet.paste(t, (x, y + 16))
        d.text((x + 4, y + 2), str(i), fill="yellow")
    out = args.out or args.strip.replace(".png", "_sheet.png")
    sheet.save(out)
    print(f"saved {out} ({n} tiles)")

if args.pick:
    idx = [int(i) for i in args.pick.split(",")]
    picked = Image.new("RGB", (TILE * len(idx), TILE), "black")
    for j, i in enumerate(idx):
        picked.paste(tiles[i], (j * TILE, 0))
    path = args.out or "pick.png"
    picked.save(path)
    print(f"saved {path} (tiles {idx})")
