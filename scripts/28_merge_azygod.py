"""Merge azygod/pixelart-172k into an atlas-shaped corpus (for g3).

    python scripts/28_merge_azygod.py

Recipe (from the 27_pilot_azygod checks):
  - nearest 32->16 downscale for everything: the pilot showed no clean 16-grid
    subset exists (icons are drawn at 32 res), yet nearest downscale stays
    readable and 94% palette-compatible, so we accept the mild aliasing
  - composite alpha onto the same gray BG as 20_stream_full
  - captions: strip the "pixel art icon of a/an " prefix -> raw description,
    matching the atlas caption style ("red box of matches ...")
  - dedupe against the atlas by sha1 of the 16x16 RGB bytes, and internally

Writes:
    data/azygod_uint8.pt          kept sprites as uint8 [N,3,16,16]
    data/captions_azygod.jsonl    {"file","caption","subject"} lines
    data/azygod_report.json       counts + uniformity histogram
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

import argparse

import numpy as np
import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--uniform", type=float, default=0.0,
                help="min 2x2-block uniformity to keep; 0 = keep all (no clean 16-grid subset exists)")
ap.add_argument("--limit", type=int, default=0, help="debug: stop after N rows")
args = ap.parse_args()

BG = (128, 128, 128, 255)
PREFIXES = ("pixel art icon of a ", "pixel art icon of an ")

from datasets import load_dataset  # noqa: E402

print("loading atlas hashes for dedupe ...")
X_atlas = torch.load(ROOT / "data" / "sprites_all_uint8.pt", map_location="cpu")
atlas_hashes = {hashlib.sha1(row.tobytes()).digest() for row in X_atlas.numpy()}
print(f"atlas: {len(X_atlas)} sprites, {len(atlas_hashes)} unique hashes")
del X_atlas

print("streaming azygod/pixelart-172k ...")
ds = load_dataset("azygod/pixelart-172k", split="train", streaming=True)

kept_x, kept_caps = [], []
seen = set()
hist = {"total": 0, "not_32": 0, "low_uniform": 0, "bad_caption": 0,
        "dup_atlas": 0, "dup_internal": 0, "kept": 0}
uni_hist = np.zeros(10)
for i, r in enumerate(ds):
    if args.limit and i >= args.limit:
        break
    hist["total"] += 1
    img = r["image"].convert("RGBA")
    if img.size != (32, 32):
        hist["not_32"] += 1
        continue
    a = np.asarray(img, dtype=np.uint8)
    b = a.reshape(16, 2, 16, 2, 4)
    uni = float(((b == b[:, :1, :, :1]).all(axis=(1, 3))).mean())
    uni_hist[int(min(uni, 0.999) * 10)] += 1
    if uni < args.uniform:
        hist["low_uniform"] += 1
        continue
    cap = str(r.get("caption", ""))
    low = cap.lower()
    if not any(low.startswith(p) for p in PREFIXES):
        hist["bad_caption"] += 1
        continue
    cap = cap[len(PREFIXES[0] if low.startswith(PREFIXES[0]) else PREFIXES[1]):]
    canvas = Image.new("RGBA", (32, 32), BG)
    canvas.alpha_composite(img)
    rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)[::2, ::2]  # nearest /2
    h = hashlib.sha1(np.ascontiguousarray(rgb).tobytes()).digest()
    if h in atlas_hashes:
        hist["dup_atlas"] += 1
        continue
    if h in seen:
        hist["dup_internal"] += 1
        continue
    seen.add(h)
    kept_x.append(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1))
    kept_caps.append({"file": f"azygod_{i}.png", "caption": cap,
                      "subject": str(r.get("category", ""))})
    hist["kept"] += 1
    if i % 20000 == 0:
        print(f"  {i} streamed, {hist['kept']} kept", flush=True)

X = torch.stack(kept_x)  # [N,3,16,16] uint8
assert len(X) > 0, "nothing kept - check filters"
torch.save(X, ROOT / "data" / "azygod_uint8.pt")
with open(ROOT / "data" / "captions_azygod.jsonl", "w", encoding="utf-8") as f:
    for c in kept_caps:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
hist["uniformity_hist"] = [int(v) for v in uni_hist]
json.dump(hist, open(ROOT / "data" / "azygod_report.json", "w"), indent=1)
print(json.dumps(hist, indent=1))
print(f"saved {len(X)} sprites -> data/azygod_uint8.pt")
