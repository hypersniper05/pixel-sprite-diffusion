"""Web UI for testing the pixel-art model.

    python scripts/26_webui.py            # then open http://localhost:7860

The model + CLIP load once and stay on the GPU. The page (scripts/webui/index.html)
calls:
  POST /generate  {prompt, ckpt, cfg, steps, seed, n, snap, eps_scale}
  POST /matrix    {prompt, ckpt, snap, row_param, row_values, col_param, col_values, seed}
Both answer {"image": "data:image/png;base64,..."}; /options lists checkpoints.
"""
import base64
import random
import glob
import importlib.util
import io
import json
import threading
import time
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

import torch
from PIL import Image, ImageDraw
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder=Path(__file__).parent / "webui")


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t04 = load_module("t04", "04_train.py")
t05 = load_module("t05", "05_sample.py")
t14 = load_module("t14", "14_train_crossattn.py")
m13 = load_module("m13", "13_model_crossattn.py")
studio = load_module("studio", "35_studio.py")   # runs, jobs, GPUs, launch/stop
app.register_blueprint(studio.bp)
GEN_LOCK = threading.Lock()   # sampling seeds the global RNG: one request at a time

def pick_device():
    """Training owns the 5090 alone; inference looks for the 3080 Ti by name."""
    for i in range(torch.cuda.device_count()):
        if "3080 Ti" in torch.cuda.get_device_name(i):
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


DEVICE = pick_device()
print(f"inference device: {torch.cuda.get_device_name(DEVICE)}")
PAL = torch.load(ROOT / "data" / "palette_full.pt", map_location="cpu")["palette"].float().to(DEVICE)
MODELS = {}  # ckpt path -> (model, abar); ~60 MB each, fine to keep a few

from transformers import AutoTokenizer, CLIPTextModel  # noqa: E402
MODEL_ID = "openai/clip-vit-base-patch32"
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
ENCODER = CLIPTextModel.from_pretrained(MODEL_ID).to(DEVICE).eval()


def get_model(ckpt):
    if ckpt not in MODELS:
        # cpu: the ckpt also carries optimizer + EMA + raw weights (~4x the
        # model) - none of that belongs on the inference GPU
        ck = torch.load(ROOT / ckpt, map_location="cpu")
        model = m13.UNetCrossAttn(**(ck.get("model_cfg") or {})).to(DEVICE)
        model.load_state_dict(ck["model"])
        model.eval()
        abar = torch.cumprod(1 - t04.cosine_betas(1000).to(DEVICE), dim=0)
        shift = float(ck.get("logsnr_shift", 0.0))  # follow the trained schedule
        if shift:
            abar = torch.sigmoid(torch.logit(abar.clamp(1e-6, 1 - 1e-6)) + shift)
        MODELS[ckpt] = (model, abar)
    return MODELS[ckpt]


def encode(text):
    with torch.no_grad():
        tok = TOKENIZER([text], padding="max_length", truncation=True, max_length=20,
                        return_tensors="pt").to(DEVICE)
        out = ENCODER(**tok)
        return out.pooler_output.float(), out.last_hidden_state.float(), tok["attention_mask"].bool()


def snap(x):
    u8 = ((x + 1) * 127.5).clamp(0, 255)
    flat = u8.permute(0, 2, 3, 1).reshape(-1, 3)
    idx = torch.cdist(flat, PAL).argmin(1)
    out = PAL[idx].view(x.shape[0], 16, 16, 3).permute(0, 3, 1, 2)
    return out / 127.5 - 1.0


def sample(prompt, ckpt, cfg, steps, seed, n, do_snap, eps_scale=1.0):
    with GEN_LOCK:      # two browsers at once must not interleave seeds or model loads
        model, abar = get_model(ckpt)
        y, ctx, mask = encode(prompt)
        torch.manual_seed(seed)
        x = t14.ddim_sample_ctx(model, abar, y.expand(n, -1), ctx.expand(n, -1, -1),
                                mask.expand(n, -1), cfg, DEVICE, steps, eps_scale)
        if do_snap:
            x = snap(x)
        return [t05.to_pil(x[i]) for i in range(n)]


def grid(tiles, cols, cell=96, row_labels=None, col_labels=None):
    """Paste tiles into a grid; optional labels left of rows / above columns."""
    lx = 70 if row_labels else 0
    ly = 22 if col_labels else 0
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (lx + cols * cell, ly + rows * (cell + 2)), "black")
    d = ImageDraw.Draw(canvas)
    if col_labels:
        for c, lab in enumerate(col_labels):
            d.text((lx + c * cell + 4, 4), str(lab), fill="yellow")
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas.paste(t.resize((cell, cell), Image.NEAREST), (lx + c * cell, ly + r * (cell + 2)))
        if row_labels:
            d.text((4, ly + r * (cell + 2) + cell // 2), str(row_labels[r]), fill="yellow")
    return canvas


def png_dataurl(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def full_prompt(req):
    p = req.get("prompt", "").strip()
    if req.get("wrap", False) and p and not p.startswith("a pixel art"):
        p = f"a pixel art of {p}"
    return p


def resolve_seed(req):
    """Seed 0 means 'pick one' - the caller gets the real value back in the response."""
    s = int(req.get("seed", 7))
    return random.randint(1, 2**31 - 1) if s == 0 else s


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/options")
def options():
    ckpts = sorted(glob.glob(str(ROOT / "runs" / "*" / "ckpt_*.pt")), key=os.path.getmtime, reverse=True)
    names = [str(Path(c).relative_to(ROOT)).replace("\\", "/") for c in ckpts]
    default = names[0] if names else ""  # newest checkpoint = the model to test
    return jsonify({"ckpts": names, "default": default})


def ckpt_ok(name):
    """Only serve checkpoints that are actually in runs/ (no path tricks, no ghosts)."""
    return name in {str(Path(c).relative_to(ROOT)).replace("\\", "/")
                    for c in glob.glob(str(ROOT / "runs" / "*" / "ckpt_*.pt"))}


CAPS = []  # every training caption, loaded at startup so any prompt can be fact-checked
CAPS_READY = threading.Event()


# ---------------------------------------------------------------- Tourney (DPO) --
# One round = 8 candidates for one bench prompt; you click the best. The whole
# round (all 8 raw sprites + which index won) is appended to data/dpo_prefs.jsonl
# immediately, so closing the browser or restarting the server never loses a pick.

def _tourney_prompts():
    """data/tourney_prompts.txt (the big taste list) if present, else the 17
    RAFT prompts. Order-preserving dedupe: an index must mean one prompt."""
    f = ROOT / "data" / "tourney_prompts.txt"
    if not f.exists():
        f = ROOT / "data" / "raft_prompts.txt"
    seen, out = set(), []
    for l in open(f, encoding="utf-8"):
        p = l.strip().lower()
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


TOURNEY = _tourney_prompts()
PREFS = ROOT / "data" / "dpo_prefs.jsonl"
PREFS_LOCK = threading.Lock()
# One round = up to 7 DPO pairs. Coverage beats repetition: one pass over many
# prompts teaches more than many passes over a few; "Another pass" raises the goal.


def prefs_counts(ckpt):
    """Rounds ranked per prompt AGAINST THIS CHECKPOINT. Picks made on another
    model don't count: DPO trains on pairs from the model it starts from."""
    counts = {}
    if PREFS.exists():
        with open(PREFS, encoding="utf-8") as fh:
            for ln in fh:
                try:
                    d = json.loads(ln)
                except Exception:
                    continue      # tolerate a torn last line after a crash
                if d.get("ckpt") == ckpt:
                    counts[d["prompt"]] = counts.get(d["prompt"], 0) + 1
    return counts


def tourney_progress(ckpt, goal=1):
    try:
        goal = max(1, min(int(goal), 20))
    except (TypeError, ValueError):
        goal = 1
    c = prefs_counts(ckpt)
    done = [i for i, p in enumerate(TOURNEY) if c.get(p, 0) >= goal]
    return {"ranked": len(done), "total": len(TOURNEY), "goal": goal, "idx": done,
            "counts": [c.get(p, 0) for p in TOURNEY],
            "rounds_all": sum(c.values())}       # every saved round for this ckpt


@app.get("/tourney/done")
def tourney_done():
    return jsonify(tourney_progress(request.args.get("ckpt", ""), request.args.get("goal", 1)))


@app.post("/tourney/undo")
def tourney_undo():
    """Remove the most recent pick for this checkpoint (a misclick)."""
    ck = str((request.get_json() or {}).get("ckpt", ""))
    goal = (request.get_json() or {}).get("goal", 1)
    with PREFS_LOCK:
        # bytes + keepends: every other line stays byte-for-byte as written
        lines = PREFS.read_bytes().splitlines(keepends=True) if PREFS.exists() else []
        for k in range(len(lines) - 1, -1, -1):
            try:
                d = json.loads(lines[k].decode("utf-8"))
            except Exception:
                continue
            if d.get("ckpt") == ck:
                del lines[k]
                tmp = PREFS.with_suffix(".jsonl.tmp")
                tmp.write_bytes(b"".join(lines))
                os.replace(tmp, PREFS)             # atomic: never a half-written file
                return jsonify({"ok": True, "undone": d["prompt"],
                                "undone_i": TOURNEY.index(d["prompt"]) if d["prompt"] in TOURNEY else -1,
                                **tourney_progress(ck, goal)})
    return jsonify({"error": "nothing to undo for this checkpoint"}), 400


@app.get("/tourney/round")
def tourney_round():
    try:
        i = int(request.args.get("i", "0"))
    except ValueError:
        return jsonify({"error": "bad round index"}), 400
    if not 0 <= i < len(TOURNEY):
        return jsonify({"error": "no such round"}), 400
    ck = request.args.get("ckpt", "")
    if not ckpt_ok(ck):
        return jsonify({"error": "unknown checkpoint - reload the page"}), 400
    seed = random.randint(1, 2**31 - 1)
    tiles = sample(TOURNEY[i], ck, 1.5, 32, seed, 8, True)
    imgs = [{"png": png_dataurl(t), "raw": base64.b64encode(t.tobytes()).decode()}
            for t in tiles]
    return jsonify({"i": i, "prompt": TOURNEY[i], "seed": seed, "imgs": imgs})


@app.post("/tourney/pick")
def tourney_pick():
    req = request.get_json() or {}
    p = str(req.get("prompt", "")).strip().lower()
    k = req.get("pick")
    raws = req.get("images", [])
    if p not in TOURNEY:
        return jsonify({"error": "prompt is not a tourney prompt"}), 400
    if not ckpt_ok(str(req.get("ckpt", ""))):
        return jsonify({"error": "unknown checkpoint"}), 400
    if len(raws) != 8 or not (isinstance(k, int) and 0 <= k < 8):
        return jsonify({"error": "need 8 images and pick in 0..7"}), 400
    try:
        dec = [base64.b64decode(r) for r in raws]
    except Exception:
        return jsonify({"error": "corrupt image payload"}), 400
    if any(len(d) != 16 * 16 * 3 for d in dec):
        return jsonify({"error": "wrong sprite size"}), 400
    rec = {"prompt": p, "pick": k, "ckpt": req["ckpt"], "seed": req.get("seed"),
           "images": [base64.b64encode(d).decode() for d in dec],
           "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    # optional touch-up: the picked sprite with a few pixels corrected by hand.
    # The trainer then uses it as the winner AND pairs it against the original,
    # a pair that differs only by the flaw.
    if req.get("fixed") is not None:
        try:
            fx = base64.b64decode(str(req["fixed"]))
        except Exception:
            return jsonify({"error": "corrupt fixed image"}), 400
        if len(fx) != 16 * 16 * 3:
            return jsonify({"error": "wrong fixed sprite size"}), 400
        if fx != dec[k]:                           # unchanged -> a plain pick
            rec["fixed"] = base64.b64encode(fx).decode()
    with PREFS_LOCK, open(PREFS, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
    return jsonify({"ok": True, **tourney_progress(req["ckpt"], req.get("goal", 1))})



def load_caps():
    global CAPS
    caps = []
    for f in ("captions.jsonl", "captions_full.jsonl", "captions_azygod.jsonl"):
        with open(ROOT / "data" / f, encoding="utf-8") as fh:
            caps += [json.loads(ln)["caption"].lower() for ln in fh]
    caps += [c.lower() for c in torch.load(ROOT / "data" / "compositional.pt",
                                           map_location="cpu")["captions"]]
    CAPS = caps
    CAPS_READY.set()
    print(f"captions loaded: {len(CAPS)} - prompts now report corpus coverage")


def corpus_hits(p):
    """How strongly the corpus actually teaches this word. 'contains' counts
    substring hits on purpose: 'apple' inside 'pineapple' is the same CLIP token."""
    if not CAPS_READY.is_set():
        return None
    p = p.lower().strip()
    exact = sum(1 for c in CAPS if c.strip() == p)
    hits = sum(1 for c in CAPS if p in c)
    return {"exact": exact, "contains": hits, "total": len(CAPS)}


@app.post("/generate")
def generate():
    req = request.get_json()
    p = full_prompt(req)
    if not p:
        return jsonify({"error": "prompt is empty"}), 400
    if not ckpt_ok(req.get("ckpt", "")):
        return jsonify({"error": "unknown checkpoint - reload the page to refresh the list"}), 400
    seed = resolve_seed(req)
    tiles = sample(p, req["ckpt"], float(req["cfg"]), int(req["steps"]), seed,
                   min(int(req.get("n", 8)), 16), bool(req.get("snap", True)),
                   float(req.get("eps_scale", 1.0)))
    # "tiles" = each sprite on its own (16x16 PNG) so the page can lay them out
    # for the screen it is on; "image" = the old one-row sheet, kept for scripts
    return jsonify({"image": png_dataurl(grid(tiles, len(tiles))),
                    "tiles": [png_dataurl(t) for t in tiles], "seed": seed,
                    "prompt": p, "corpus": corpus_hits(p)})


@app.post("/matrix")
def matrix():
    req = request.get_json()
    p = full_prompt(req)
    if not p:
        return jsonify({"error": "prompt is empty"}), 400
    if not ckpt_ok(req.get("ckpt", "")):
        return jsonify({"error": "unknown checkpoint - reload the page to refresh the list"}), 400
    seed = resolve_seed(req)  # one random draw per request so all cells share it
    base = {"cfg": 1.5, "steps": 32, "eps_scale": 1.0, "seed": seed}
    row_p, col_p = req["row_param"], req["col_param"]
    row_v = [float(v) for v in str(req["row_values"]).replace(" ", "").split(",") if v]
    col_v = [float(v) for v in str(req["col_values"]).replace(" ", "").split(",") if v]
    if len(row_v) * len(col_v) > 36:
        return jsonify({"error": "matrix too big (max 36 cells)"}), 400
    tiles, rlabs = [], []
    clabs = [f"{col_p}={cv:g}" for cv in col_v]
    for rv in row_v:
        rlabs.append(f"{row_p}={rv:g}")
        for cv in col_v:
            args = dict(base)
            args[row_p], args[col_p] = rv, cv
            tiles += sample(p, req["ckpt"], args["cfg"], int(args["steps"]),
                            int(args["seed"]), 1, bool(req.get("snap", True)),
                            args["eps_scale"])
    return jsonify({"image": png_dataurl(grid(tiles, len(col_v),
                                              row_labels=rlabs, col_labels=clabs)),
                    "seed": seed, "corpus": corpus_hits(p)})


if __name__ == "__main__":
    threading.Thread(target=load_caps, daemon=True).start()  # scan ~15 s in background
    ckpts = sorted(glob.glob(str(ROOT / "runs" / "*" / "ckpt_*.pt")), key=os.path.getmtime,
                   reverse=True)
    if ckpts:  # warm the newest model; with no checkpoints yet (fresh training)
        default = str(Path(ckpts[0]).relative_to(ROOT)).replace("\\", "/")
        print(f"loading {default} ...")
        get_model(default)   # the page still works - models load on first generate
    else:
        print("no checkpoints yet - CLIP warm, models load on demand")
    print("ready: http://localhost:7860")
    app.run(host="0.0.0.0", port=7860)
