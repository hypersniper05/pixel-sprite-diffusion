"""Text-to-pixel-art (16x16 sprites) with ONNX Runtime - no PyTorch, no transformers.

    pip install onnxruntime numpy pillow
    python pixelart_onnx.py "red dragon" --model small --n 8 --out dragon.png

Needs the files of the model folder next to each other (see config.json):
unet_<size>.onnx, clip_text.onnx, clip_merges.txt, config.json.

The pipeline: prompt -> CLIP tokens -> CLIP text encoder -> DDIM sampler with
classifier-free guidance over a small U-Net -> snap to the training palette.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import unicodedata
from pathlib import Path

import numpy as np

SOT, EOT = 49406, 49407
_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


# ------------------------------------------------------------------ tokenizer --

def _byte_chars():
    """GPT-2 / CLIP byte -> printable character table."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class ClipTokenizer:
    """CLIP's byte-pair tokenizer, from its merge list alone (the vocabulary
    follows from the merges: 256 bytes, 256 word-final bytes, one per merge)."""

    def __init__(self, merges_path):
        lines = Path(merges_path).read_text(encoding="utf-8").split("\n")
        merges = [tuple(ln.split()) for ln in lines if ln]
        self.byte = _byte_chars()
        vocab = list(self.byte.values())
        vocab += [v + "</w>" for v in vocab]
        vocab += ["".join(m) for m in merges]
        vocab += ["<|startoftext|>", "<|endoftext|>"]
        self.ids = {tok: i for i, tok in enumerate(vocab)}
        self.rank = {m: i for i, m in enumerate(merges)}
        self.cache = {}

    @staticmethod
    def words(text):
        """Split like CLIP: contractions, letter runs, single digits, symbol runs."""
        text = " ".join(unicodedata.normalize("NFC", text).split()).lower()
        out, i, n = [], 0, len(text)
        while i < n:
            c = text[i]
            hit = next((k for k in _CONTRACTIONS if text.startswith(k, i)), None)
            if hit:
                out.append(hit)
                i += len(hit)
            elif c.isspace():
                i += 1
            elif unicodedata.category(c)[0] == "N":
                out.append(c)
                i += 1
            else:
                letter = unicodedata.category(c)[0] == "L"
                j = i + 1
                while j < n and not text[j].isspace() and unicodedata.category(text[j])[0] != "N" \
                        and (unicodedata.category(text[j])[0] == "L") == letter:
                    j += 1
                out.append(text[i:j])
                i = j
        return out

    def bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = [self.byte[b] for b in word.encode("utf-8")]
        parts[-1] += "</w>"
        while len(parts) > 1:
            pairs = [(self.rank.get((parts[k], parts[k + 1]), math.inf), k) for k in range(len(parts) - 1)]
            best, at = min(pairs)
            if best == math.inf:
                break
            a, b = parts[at], parts[at + 1]
            merged, k = [], 0
            while k < len(parts):
                if k < len(parts) - 1 and parts[k] == a and parts[k + 1] == b:
                    merged.append(a + b)
                    k += 2
                else:
                    merged.append(parts[k])
                    k += 1
            parts = merged
        self.cache[word] = parts
        return parts

    def __call__(self, text, max_len=20):
        """-> (input_ids [1,max_len] int64, attention_mask [1,max_len] int64), padded with <|endoftext|>."""
        toks = [self.ids.get(p, EOT) for w in self.words(text) for p in self.bpe(w)]
        ids = [SOT] + toks[:max_len - 2] + [EOT]
        mask = [1] * len(ids) + [0] * (max_len - len(ids))
        ids += [EOT] * (max_len - len(ids))
        return np.array([ids], np.int64), np.array([mask], np.int64)


# -------------------------------------------------------------------- sampler --

def alphas_cumprod(timesteps=1000, logsnr_shift=0.0):
    """Cosine noise schedule, shifted in log-SNR the way the models were trained."""
    t = np.linspace(0, timesteps, timesteps + 1, dtype=np.float64) / timesteps
    ab = np.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    ab = ab / ab[0]
    betas = np.clip(1 - ab[1:] / ab[:-1], 1e-5, 0.999)
    ab = np.cumprod(1 - betas)
    if logsnr_shift:
        ab = np.clip(ab, 1e-6, 1 - 1e-6)
        ab = 1 / (1 + np.exp(-(np.log(ab / (1 - ab)) + logsnr_shift)))
    return ab


def ddim_steps(n_steps, timesteps=1000):
    return np.rint(np.linspace(timesteps - 1, 0, min(n_steps, timesteps))).astype(np.int64).tolist()


class PixelArt:
    def __init__(self, folder, model="small", providers=None, threads=0):
        import onnxruntime as ort

        self.folder = Path(folder)
        self.cfg = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        if model not in self.cfg["models"]:
            raise ValueError(f"unknown model {model!r}; have {sorted(self.cfg['models'])}")
        self.model = model
        self.tok = ClipTokenizer(self.folder / self.cfg["merges"])
        self.palette = np.frombuffer(base64.b64decode(self.cfg["palette_b64"]), np.uint8).reshape(-1, 3)
        self.abar = alphas_cumprod(self.cfg["timesteps"], self.cfg["logsnr_shift"])
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        providers = providers or ["CPUExecutionProvider"]
        self.clip = ort.InferenceSession(str(self.folder / self.cfg["clip"]), opts, providers=providers)
        self.unet = ort.InferenceSession(str(self.folder / self.cfg["models"][model]["file"]), opts,
                                         providers=providers)

    def encode(self, prompt):
        ids, mask = self.tok(prompt, self.cfg["max_len"])
        pooled, hidden = self.clip.run(["pooled", "hidden"], {"input_ids": ids, "attention_mask": mask})
        return pooled.astype(np.float32), hidden.astype(np.float32), mask.astype(bool)

    def eps(self, x, t, y, ctx, mask):
        tb = np.full((x.shape[0],), t, np.int64)
        return self.unet.run(["eps"], {"x": x, "t": tb, "y": y, "ctx": ctx, "mask": mask})[0]

    def sample(self, prompt, n=1, steps=None, cfg=None, seed=None, noise=None, snap=True):
        """-> uint8 array [n,16,16,3]. `noise` ([n,3,16,16]) overrides the seed."""
        steps = steps or self.cfg["steps"]
        cfg = self.cfg["cfg"] if cfg is None else cfg
        y, ctx, mask = self.encode(prompt)
        y, ctx, mask = (np.repeat(a, n, 0) for a in (y, ctx, mask))
        mask_u = np.zeros_like(mask)
        mask_u[:, 0] = True                      # the trained "no prompt" signal: zeros, token 0 visible
        yy = np.concatenate([y, np.zeros_like(y)])
        cc = np.concatenate([ctx, np.zeros_like(ctx)])
        mm = np.concatenate([mask, mask_u])
        if noise is None:
            noise = np.random.default_rng(seed).standard_normal((n, 3, 16, 16))
        x = noise.astype(np.float32)
        ts = ddim_steps(steps, self.cfg["timesteps"])
        for j, t in enumerate(ts):
            e = self.eps(np.concatenate([x, x]), t, yy, cc, mm)
            e = e[n:] + cfg * (e[:n] - e[n:])
            a_now = self.abar[t]
            a_next = self.abar[ts[j + 1]] if j + 1 < len(ts) else 1.0
            x0 = np.clip((x - math.sqrt(1 - a_now) * e) / math.sqrt(a_now), -1, 1)
            x = (math.sqrt(a_next) * x0 + math.sqrt(1 - a_next) * e).astype(np.float32)
        img = np.clip((np.clip(x, -1, 1) + 1) * 127.5, 0, 255).transpose(0, 2, 3, 1)
        if snap:
            flat = img.reshape(-1, 1, 3)
            pal = self.palette.astype(np.float32)[None]
            idx = np.concatenate([((flat[i:i + 256] - pal) ** 2).sum(-1).argmin(1)
                                  for i in range(0, len(flat), 256)])
            return self.palette[idx].reshape(n, 16, 16, 3)
        return np.rint(img).astype(np.uint8)


def sheet(imgs, scale=16, cols=None):
    """Tile [n,16,16,3] uint8 sprites into one PIL image, upscaled with hard pixels."""
    from PIL import Image

    n = len(imgs)
    cols = cols or min(n, 8)
    rows = (n + cols - 1) // cols
    canvas = np.zeros((rows * 16, cols * 16, 3), np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16] = im
    return Image.fromarray(canvas).resize((cols * 16 * scale, rows * 16 * scale), Image.NEAREST)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prompt")
    ap.add_argument("--model", default="small", help="small, large or xl")
    ap.add_argument("--models-dir", default=str(Path(__file__).resolve().parent / "onnx"))
    ap.add_argument("--n", type=int, default=8, help="how many sprites")
    ap.add_argument("--steps", type=int, default=None, help="sampling steps (default 32)")
    ap.add_argument("--cfg", type=float, default=None, help="guidance strength (default 1.5)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--scale", type=int, default=16, help="output pixels per sprite pixel")
    ap.add_argument("--out", default="sprites.png")
    a = ap.parse_args()
    pa = PixelArt(a.models_dir, a.model)
    sheet(pa.sample(a.prompt, a.n, a.steps, a.cfg, a.seed), a.scale).save(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
