"""Export the final models to ONNX for use without PyTorch (browser, MCP server).

    python scripts/40_export_onnx.py            # all of final/*.pt + the text encoder
    python scripts/40_export_onnx.py --only small

Writes release/onnx/:
  unet_<size>.onnx   the denoiser. Inputs x[B,3,16,16] t[B] y[B,512] ctx[B,20,512]
                     mask[B,20] -> eps[B,3,16,16]
  clip_text.onnx     CLIP ViT-B/32 text encoder. input_ids, attention_mask [B,20]
                     -> pooled[B,512], hidden[B,20,512]
  clip_merges.txt    the tokenizer's merge list (the vocabulary follows from it)
  config.json        schedule, defaults, palette, file list

Weights are STORED as float16 and cast back to float32 when the file is loaded,
so the files are half the size and still run on every ONNX Runtime backend
(plain float16 maths has no CPU kernels for most operators).
"""
import argparse
import base64
import importlib.util
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "release" / "onnx"
MAX_LEN = 20
CLIP_ID = "openai/clip-vit-base-patch32"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def store_fp16(path, min_elems=64):
    """Rewrite float32 weights as float16 + a Cast back to float32. Returns max abs rounding error."""
    model = onnx.load(str(path))
    g = model.graph
    casts, worst = [], 0.0
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elems:
            continue        # (keeping biases/norm scales float32 was tried: no gain in accuracy)
        half = arr.astype(np.float16)
        worst = max(worst, float(np.abs(half.astype(np.float32) - arr).max()))
        name = init.name
        g.initializer.remove(init)
        g.initializer.append(numpy_helper.from_array(half, name + "_f16"))
        casts.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT,
                                      name="cast_" + name))
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return worst


def store_q8(path, min_elems=4096, axis_mode="out", skip=()):
    """Text encoder only: big weight matrices as uint8 with a float scale and offset per row (or per
    column, whichever rounds better), turned back into float32 when the file is loaded. The maths stays
    float, so this is far gentler than int8 inference: token states keep cosine > 0.999. Measured on the
    denoisers it is NOT safe (8-bit changed ~half the pixels), so those stay float16."""
    model = onnx.load(str(path))
    g = model.graph
    pre, n_q = [], 0
    gathered = {n.input[0] for n in g.node if n.op_type == "Gather"}

    def axes(name, arr):
        if axis_mode == "best":
            return (0, arr.ndim - 1)
        # "out": one scale per output feature - a table row for embeddings, a column for MatMul weights
        return (0,) if name in gathered else (arr.ndim - 1,)
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        name = init.name
        if arr.size < min_elems or arr.ndim < 2 or any(s in name for s in skip):
            if arr.size >= 64:
                g.initializer.remove(init)
                g.initializer.append(numpy_helper.from_array(arr.astype(np.float16), name + "_f16"))
                pre.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT,
                                            name="cast_" + name))
            continue
        best = None
        for axis in axes(name, arr):
            red = tuple(i for i in range(arr.ndim) if i != axis)
            lo, hi = arr.min(red, keepdims=True), arr.max(red, keepdims=True)
            scale = np.maximum(hi - lo, 1e-12) / 255.0
            q = np.rint((arr - lo) / scale).astype(np.uint8)
            err = float(((q.astype(np.float32) * scale + lo - arr) ** 2).mean())
            if best is None or err < best[0]:
                best = (err, q, scale.astype(np.float32), lo.astype(np.float32))
        _, q, scale, lo = best
        g.initializer.remove(init)
        g.initializer.extend([numpy_helper.from_array(q, name + "_q8"),
                              numpy_helper.from_array(scale, name + "_scale"),
                              numpy_helper.from_array(lo, name + "_lo")])
        pre += [helper.make_node("Cast", [name + "_q8"], [name + "_qf"], to=TensorProto.FLOAT, name="qc_" + name),
                helper.make_node("Mul", [name + "_qf", name + "_scale"], [name + "_qs"], name="qm_" + name),
                helper.make_node("Add", [name + "_qs", name + "_lo"], [name], name="qa_" + name)]
        n_q += 1
    nodes = pre + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return n_q


def export_unet(name, m13):
    ck = torch.load(ROOT / "final" / f"{name}.pt", map_location="cpu", weights_only=False)
    net = m13.UNetCrossAttn(**ck["model_cfg"]).eval()
    net.load_state_dict(ck["model"])
    b = 2
    args = (torch.randn(b, 3, 16, 16), torch.randint(0, 1000, (b,)), torch.randn(b, 512),
            torch.randn(b, MAX_LEN, 512), torch.ones(b, MAX_LEN, dtype=torch.bool))
    path = OUT / f"unet_{name}.onnx"
    dyn = {k: {0: "batch"} for k in ("x", "t", "y", "ctx", "mask", "eps")}
    torch.onnx.export(net, args, str(path), input_names=["x", "t", "y", "ctx", "mask"],
                      output_names=["eps"], dynamic_axes=dyn, opset_version=17, dynamo=False)
    err = store_fp16(path)
    print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MB (float16 rounding <= {err:.2e})", flush=True)
    return {"file": path.name, "params": sum(v.numel() for v in ck["model"].values()),
            "epoch": ck["epoch"], "bytes": path.stat().st_size, "logsnr_shift": ck["logsnr_shift"]}


class ClipText(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, input_ids, attention_mask):
        o = self.enc(input_ids=input_ids, attention_mask=attention_mask)
        return o.pooler_output, o.last_hidden_state


def export_clip():
    from transformers import AutoTokenizer, CLIPTextModel

    enc = CLIPTextModel.from_pretrained(CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(CLIP_ID)
    t = tok(["red dragon egg", "a"], padding="max_length", truncation=True, max_length=MAX_LEN,
            return_tensors="pt")
    path = OUT / "clip_text.onnx"
    dyn = {k: {0: "batch"} for k in ("input_ids", "attention_mask", "pooled", "hidden")}
    torch.onnx.export(ClipText(enc), (t["input_ids"], t["attention_mask"]), str(path),
                      input_names=["input_ids", "attention_mask"], output_names=["pooled", "hidden"],
                      dynamic_axes=dyn, opset_version=17, dynamo=False)
    n_q = store_q8(path)
    print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MB ({n_q} weight matrices stored as 8-bit)", flush=True)
    # merge list: the tokenizer's vocabulary is 256 bytes + 256 word-final bytes + one entry per merge
    from huggingface_hub import hf_hub_download
    merges = Path(hf_hub_download(CLIP_ID, "merges.txt")).read_text(encoding="utf-8").split("\n")
    n_merges = len(tok.get_vocab()) - 512 - 2
    body = [ln for ln in merges[1:] if ln][:n_merges]     # [0] is the "#version" header; real merges may start with #
    assert len(body) == n_merges, (len(body), n_merges)
    (OUT / "clip_merges.txt").write_text("\n".join(body) + "\n", encoding="utf-8", newline="\n")
    print(f"clip_merges.txt: {len(body)} merges", flush=True)
    return path.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="one size, or 'clip'")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg_path = OUT / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {"models": {}}
    man = json.loads((ROOT / "final" / "manifest.json").read_text(encoding="utf-8"))
    m13 = _load("m13", "13_model_crossattn.py")
    for name in man:
        if a.only in (None, name):
            info = export_unet(name, m13)
            shift = info.pop("logsnr_shift")
            cfg["models"][name] = {**info, "held_out_loss": man[name]["held_out_loss"]}
            cfg["logsnr_shift"] = shift
    if a.only in (None, "clip"):
        cfg["clip"] = export_clip()
        cfg["merges"] = "clip_merges.txt"
    pal = torch.load(ROOT / "data" / "palette_full.pt", map_location="cpu")["palette"].numpy().astype(np.uint8)
    cfg.update(timesteps=1000, max_len=MAX_LEN, steps=32, cfg=1.5, size=16,
               palette_b64=base64.b64encode(pal.tobytes()).decode())
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"wrote {cfg_path}")


if __name__ == "__main__":
    main()
