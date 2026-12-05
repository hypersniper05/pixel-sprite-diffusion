"""Stage D step 1: synthesize compositional training pairs.

    python scripts/16_build_compositional.py

The lesson from c1: cross-attention has the BINDING mechanism but every
Atlas caption describes ONE object, so nothing ever taught it to use it.
This builds the data that does: two real sprites side by side, captioned
"a red sword and a blue shield" - where the colors are MEASURED from the
sprite pixels, so the caption is ground truth by construction.

Pairs always get DIFFERENT colors, so the only way to get both objects
right is to route each color word to the right object - exactly what the
swap test asks. Same 128-gray background and [-1,1] scaling as training.

Output: data/compositional.pt {img, pooled, seq, mask, captions}
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
DATA = ROOT / "data"

import json
import random

import numpy as np
import torch
from PIL import Image

N_PAIRS = 20_000
SEED = 0
BG = (128, 128, 128, 255)

# Hue edges -> words. Red wraps 0/360, so it owns both end bins; brown is
# dark orange, applied after the hue vote.
HUE_EDGES = [15, 45, 70, 170, 200, 260, 290, 345]
HUE_WORDS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple",
             "pink", "red"]


def color_word(img):
    """Dominant color word of a sprite, or None if not clearly colored."""
    a = np.asarray(img, dtype=np.float32)
    m = a[..., 3] > 127
    if m.sum() < 16:
        return None
    rgb = a[..., :3][m] / 255.0
    mx = rgb.max(1)
    v = mx
    s = (mx - rgb.min(1)) / np.maximum(mx, 1e-6)
    sat = (s > 0.35) & (v > 0.15)
    if sat.mean() < 0.5:
        return None                      # mostly gray/black/white -> skip
    px = rgb[sat]
    p_mx, p_mn = px.max(1), px.min(1)
    p_d = np.maximum(p_mx - p_mn, 1e-6)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    hue = np.where(r >= g, np.where(r >= b, (g - b) / p_d, 4 + (r - g) / p_d),
                   np.where(g >= b, 2 + (b - r) / p_d, 6 + (r - g) / p_d)) * 60
    hue %= 360
    words = np.array(HUE_WORDS)[np.digitize(hue, HUE_EDGES)]
    uniq, cnts = np.unique(words, return_counts=True)
    if cnts.max() / cnts.sum() < 0.6:
        return None                      # two competing colors -> skip
    word = uniq[np.argmax(cnts)]
    if word == "orange" and v[sat].mean() < 0.55:
        word = "brown"
    return word


def main():
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in open(DATA / "captions.jsonl", encoding="utf-8")]
    by_subject = {}
    for i, r in enumerate(rows):
        by_subject.setdefault(r["subject"], []).append(i)
    subjects = sorted(by_subject)
    print(f"{len(subjects)} subjects available")

    def load_small(i):
        img = Image.open(DATA / "sprites" / rows[i]["file"]).convert("RGBA")
        return img.resize((8, 8), Image.BOX)     # exact 2x2 box average

    cache, pairs = {}, []
    tries = 0
    while len(pairs) < N_PAIRS and tries < N_PAIRS * 20:
        tries += 1
        s1, s2 = rng.sample(subjects, 2)
        i1, i2 = rng.choice(by_subject[s1]), rng.choice(by_subject[s2])
        imgs, words, ok = [], [], True
        for i in (i1, i2):
            if i not in cache:
                im = load_small(i)
                cache[i] = (im, color_word(im))
            im, w = cache[i]
            if w is None:
                ok = False
                break
            imgs.append(im)
            words.append(w)
        if not ok or words[0] == words[1]:
            continue                      # need two DIFFERENT clear colors
        pairs.append((i1, i2, words, s1, s2))

    print(f"built {len(pairs)} pairs in {tries} tries "
          f"({len(cache)} sprites inspected)")

    # Composite: left = first noun, right = second; vertically centered.
    xs = torch.empty(len(pairs), 3, 16, 16)
    caps = []
    for k, (i1, i2, (w1, w2), s1, s2) in enumerate(pairs):
        canvas = Image.new("RGBA", (16, 16), BG)
        canvas.paste(cache[i1][0], (0, 4), cache[i1][0])
        canvas.paste(cache[i2][0], (8, 4), cache[i2][0])
        arr = np.asarray(canvas.convert("RGB"), dtype=np.float32)
        xs[k] = torch.from_numpy(arr / 127.5 - 1.0).permute(2, 0, 1)
        caps.append(f"a {w1} {s1} and a {w2} {s2}")

    # Encode captions with the same frozen CLIP (both conditioning paths).
    device = torch.device("cuda:0")
    from transformers import AutoTokenizer, CLIPTextModel
    mid = "openai/clip-vit-base-patch32"
    tokenizer = AutoTokenizer.from_pretrained(mid)
    encoder = CLIPTextModel.from_pretrained(mid).to(device).eval()
    pooled, seqs, masks = [], [], []
    with torch.no_grad():
        for i in range(0, len(caps), 256):
            tok = tokenizer(caps[i:i + 256], padding="max_length", truncation=True,
                            max_length=20, return_tensors="pt").to(device)
            out = encoder(**tok)
            pooled.append(out.pooler_output.float().cpu())
            seqs.append(out.last_hidden_state.float().half().cpu())
            masks.append(tok["attention_mask"].bool().cpu())

    torch.save({"img": xs, "pooled": torch.cat(pooled),
                "seq": torch.cat(seqs), "mask": torch.cat(masks), "captions": caps},
               DATA / "compositional.pt")
    print(f"saved {len(caps)} compositional pairs, e.g.:")
    for c in caps[:5]:
        print("  ", c)


if __name__ == "__main__":
    main()
