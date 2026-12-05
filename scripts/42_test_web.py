"""Check the browser code (web/pixelart.js) against the Python runtime, using Node.

    python scripts/42_test_web.py

Writes reference token ids / schedule values from release/pixelart_onnx.py (itself
checked against PyTorch by 41_verify_onnx.py) and runs scripts/web_test/test_pixelart.mjs.
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "release"))
sys.path.insert(0, str(ROOT / "scripts"))
import pixelart_onnx as po  # noqa: E402

EDGE = ["", " ", "a", "RED Dragon  egg", "knight's sword", "it's 'tis don't we'll I'd they've I'm",
        "sword+1, shield (broken)!!", "café crème", "naïve façade", "日本語 の 剣", "emoji 🔥 sword",
        "x" * 80, "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty twenty-one", "health potion #3", "50% off",
        "under_score", "tab\tseparated\nlines", "32x32 pixel-art", "$100 gold coin", "...", "a.b,c;d",
        "x² + ½", "İstanbul ǅ", "ﬁre sword"]


def main():
    onnx_dir = ROOT / "release" / "onnx"
    cfg = json.loads((onnx_dir / "config.json").read_text(encoding="utf-8"))
    tok = po.ClipTokenizer(onnx_dir / cfg["merges"])
    caps = []
    with open(ROOT / "data" / "captions_full.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            caps.append(d.get("caption") or d.get("text") or next(v for v in d.values() if isinstance(v, str)))
    random.Random(2).shuffle(caps)
    tokens = []
    for t in EDGE + caps[:20000]:
        ids, mask = tok(t, cfg["max_len"])
        tokens.append([t, ids[0].tolist(), mask[0].tolist()])
    ref = dict(max_len=cfg["max_len"], timesteps=cfg["timesteps"], logsnr_shift=cfg["logsnr_shift"],
               tokens=tokens, abar=po.alphas_cumprod(cfg["timesteps"], cfg["logsnr_shift"]).tolist(),
               ddim={str(n): po.ddim_steps(n, cfg["timesteps"]) for n in (1, 2, 4, 8, 16, 32, 50, 64, 100, 128, 1000)})
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "ref.json"
        p.write_text(json.dumps(ref), encoding="utf-8")
        r = subprocess.run(["node", str(ROOT / "scripts" / "web_test" / "test_pixelart.mjs"), str(p),
                            str(onnx_dir / cfg["merges"])])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
