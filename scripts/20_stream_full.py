"""Full pull: stream the ENTIRE pixel-art atlas, keep what we don't have yet.

    python scripts/20_stream_full.py

01 took the first 100k rows of the stream. This streams all 1.4M rows and
keeps every sprite whose PIXEL CONTENT we don't already have (sha1 of the
raw RGBA bytes - stream order can change, pixels cannot). Writes:

    data/sprites_full/*.png        the new sprites (names continue 100000+)
    data/captions_full.jsonl       their captions, same schema as before
    data/sprites_all_uint8.pt      ALL 1.4M as uint8 RGB-on-gray [N,3,16,16]
                                   (row order = captions.jsonl THEN captions_full.jsonl)
    data/full_report.json          counts + subject stats: does the full atlas
                                   really hold ~14x more of every subject?
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
DATA = ROOT / "data"

import hashlib
import json

import numpy as np
import torch
from PIL import Image
from datasets import load_dataset

BG = (128, 128, 128, 255)
WEAK = ["castle", "house", "ship", "potion", "sword", "tree", "cat"]  # subjects we track


def pixel_hash(img):
    return hashlib.sha1(img.convert("RGBA").tobytes()).hexdigest()


def composite_uint8(img):
    canvas = Image.new("RGBA", (16, 16), BG)
    canvas = Image.alpha_composite(canvas, img.convert("RGBA"))
    return torch.from_numpy(np.asarray(canvas.convert("RGB"), dtype=np.uint8)).permute(2, 0, 1).contiguous()


def main():
    # Pass 1: hash + cache the 100k we already have.
    old_rows = [json.loads(l) for l in open(DATA / "captions.jsonl", encoding="utf-8")]
    seen, old_chunks = set(), []
    for i, r in enumerate(old_rows):
        img = Image.open(DATA / "sprites" / r["file"])
        seen.add(pixel_hash(img))
        old_chunks.append(composite_uint8(img)[None])
        if (i + 1) % 20000 == 0:
            print(f"existing: {i + 1}/{len(old_rows)} hashed", flush=True)
    old_count = len(old_rows)

    # Pass 2: stream everything, keep unseen pixels.
    print("Streaming the full atlas ...", flush=True)
    ds = load_dataset("Angais/pixel-art-atlas-1.4m", split="train", streaming=True)
    out_dir = DATA / "sprites_full"
    out_dir.mkdir(exist_ok=True)
    new_rows, new_chunks = [], []
    n_seen = n_dup = n_odd = 0
    for row in ds:
        n_seen += 1
        img = row["image"]
        if img.size != (16, 16):
            n_odd += 1
            continue
        h = pixel_hash(img)
        if h in seen:
            n_dup += 1
            continue
        seen.add(h)
        name = f"{old_count + len(new_rows):06d}.png"
        img.save(out_dir / name)
        new_rows.append({"file": name,
                         "caption": row["caption"].strip(),
                         "subject": str(row["subject"]).strip().lower()})
        new_chunks.append(composite_uint8(img)[None])
        if len(new_rows) % 50000 == 0:
            print(f"streamed {n_seen}, kept {len(new_rows)} new "
                  f"({n_dup} dupes, {n_odd} odd-size)", flush=True)

    with open(DATA / "captions_full.jsonl", "w", encoding="utf-8") as f:
        for c in new_rows:
            f.write(json.dumps(c) + "\n")

    all_uint8 = torch.cat(old_chunks + new_chunks)
    torch.save(all_uint8, DATA / "sprites_all_uint8.pt")
    print(f"saved {all_uint8.shape[0]} sprites -> {DATA / 'sprites_all_uint8.pt'}")

    # Subject stats: old slice vs the new remainder.
    def counts(rows):
        c = {}
        for r in rows:
            c[r["subject"]] = c.get(r["subject"], 0) + 1
        return c

    old_c, new_c = counts(old_rows), counts(new_rows)
    report = {"rows_seen": n_seen, "new_kept": len(new_rows), "dupes": n_dup,
              "odd_size": n_odd,
              "subjects_old": len(old_c), "subjects_new": len(new_c),
              "weak_subjects": {s: {"old": old_c.get(s, 0), "new": new_c.get(s, 0)}
                                for s in WEAK}}
    with open(DATA / "full_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
