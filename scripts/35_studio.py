"""Studio API for the web UI: everything that is not inference or the Tourney.

Registered by 26_webui.py as a Flask blueprint:

  GET  /api/meta                 model sizes, devices, limits
  GET  /api/status               GPUs + jobs started from the UI (poll this)
  GET  /api/runs                 every run under runs/ with a run_log.jsonl
  GET  /api/runs/<run>           one run: config, per-epoch rows, loss series, images
  GET  /runs/<run>/<file>.png    sample grids (whitelisted names only)
  GET  /api/jobs/<id>/log        tail of a job's console output
  GET  /api/prefs                rounds ranked per checkpoint (Tourney data)
  POST /api/train/start          launch scripts/31_train.py
  POST /api/dpo/start            launch scripts/34_dpo.py
  POST /api/jobs/<id>/stop       stop a job (kills its process tree)

Safety: the server listens on all interfaces so a phone can reach it, but it
has no login. So (1) the POST endpoints here only answer private-network
clients (loopback, home LAN ranges, Tailscale 100.64/10), and (2) a job is
never a free-form command: the script is fixed and every argument is validated
against a whitelist before it is passed as a list (no shell).

Jobs are detached processes: restarting the web UI does not stop a training
run. The registry (runs/_jobs/jobs.json) is what lets the UI find them again.
"""
import ctypes
import importlib.util
import ipaddress
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
from flask import Blueprint, abort, jsonify, request, send_file

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
JOBS_DIR = RUNS / "_jobs"
JOBS_FILE = JOBS_DIR / "jobs.json"
PREFS = ROOT / "data" / "dpo_prefs.jsonl"
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
PY = str(VENV_PY) if VENV_PY.exists() else sys.executable

bp = Blueprint("studio", __name__)
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,39}$")
IMG_RE = re.compile(r"^(samples_ep\d+|grid_ep\d+|grid_r\d+)\.png$")
CKPT_RE = re.compile(r"^runs/[A-Za-z0-9_\-]+/ckpt_[A-Za-z0-9_]+\.pt$")
PRIVATE_NETS = [ipaddress.ip_network(n) for n in
                ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
                 "100.64.0.0/10", "::1/128", "fc00::/7", "fe80::/10")]
LOCK = threading.Lock()


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Bad(Exception):
    """A request the user can fix; the message is shown in the UI."""


@bp.errorhandler(Bad)
def _bad(e):
    return jsonify({"error": str(e)}), 400


def require_private():
    try:
        ip = ipaddress.ip_address(request.remote_addr or "")
    except ValueError:
        abort(403)
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    if not any(ip in n for n in PRIVATE_NETS):
        abort(403)


# ------------------------------------------------------------------ processes --

def pid_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))   # QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == 259                             # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_tree(pid):
    if os.name == "nt":      # the venv python.exe is a launcher; the real work is its child
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                       capture_output=True, timeout=20)
    else:
        os.kill(int(pid), 15)


# ----------------------------------------------------------------------- jobs --

def _jobs_read():
    try:
        return json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _jobs_write(jobs):
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = JOBS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs[-60:], indent=1), encoding="utf-8")
    os.replace(tmp, JOBS_FILE)


def job_state(job):
    """running | finished | stopped | failed - worked out, never trusted from disk."""
    if pid_alive(job.get("pid")):
        return "running"
    if job.get("stopped"):
        return "stopped"
    run = parse_run(job["run"])
    if run and run["ended"] and run["ended_at"] >= job["started"]:
        return "finished"
    return "failed"


def job_view(job):
    v = {k: job.get(k) for k in ("id", "kind", "name", "run", "device", "started", "cmd")}
    v["state"] = job_state(job)
    run = parse_run(job["run"]) if v["state"] == "running" else None
    v["progress"] = run["progress"] if run else None
    return v


def running_on(device):
    return [j for j in _jobs_read() if j.get("device") == device and pid_alive(j.get("pid"))]


def launch(kind, name, run, device, args):
    with LOCK:
        busy = running_on(device)
        if busy:
            raise Bad(f"{device} is already running the job '{busy[0]['name']}' - stop it or pick another GPU")
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        jid = time.strftime("%Y%m%d-%H%M%S") + "-" + kind
        log = JOBS_DIR / f"{jid}.log"
        cmd = [PY, "-u"] + [str(a) for a in args]
        flags = 0
        if os.name == "nt":      # own process group + no console: survives a UI restart
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        with open(log, "wb") as fh:
            p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, creationflags=flags,
                                 env={**os.environ, "PYTHONUNBUFFERED": "1"})
        job = {"id": jid, "kind": kind, "name": name, "run": run, "device": device,
               "pid": p.pid, "started": time.time(), "cmd": " ".join(str(a) for a in args),
               "log": log.name}
        jobs = _jobs_read()
        jobs.append(job)
        _jobs_write(jobs)
        return job


# ----------------------------------------------------------------------- GPUs --

_GPU_CACHE = {"t": 0.0, "v": []}


def gpus():
    """torch's device order (what --device means) joined to nvidia-smi's live
    numbers by card name - the two tools number the cards differently."""
    if time.time() - _GPU_CACHE["t"] < 3:
        return _GPU_CACHE["v"]
    smi = {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=6).stdout
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) == 5:
                smi.setdefault(f[0], []).append(f[1:])
    except Exception:
        pass
    jobs = [j for j in _jobs_read() if pid_alive(j.get("pid"))]
    res = []
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        row = (smi.get(name) or [None]).pop(0) if smi.get(name) else None
        dev = f"cuda:{i}"

        def num(k):
            try:
                return float(row[k])
            except Exception:
                return None
        res.append({"device": dev, "name": name.replace("NVIDIA GeForce ", ""),
                    "mem_used": num(0), "mem_total": num(1), "util": num(2), "temp": num(3),
                    "job": next((j["name"] for j in jobs if j.get("device") == dev), None)})
    _GPU_CACHE.update(t=time.time(), v=res)
    return res


def device_ok(device):
    return device in {f"cuda:{i}" for i in range(torch.cuda.device_count())}


# ----------------------------------------------------------------------- runs --

_RUN_CACHE = {}


def _downsample(pts, n=500):
    if len(pts) <= n:
        return pts
    k = len(pts) / n
    out = []
    for b in range(n):
        seg = pts[int(b * k):max(int((b + 1) * k), int(b * k) + 1)]
        out.append([seg[len(seg) // 2][0], round(sum(p[1] for p in seg) / len(seg), 5)])
    return out


def parse_run(run):
    """Read runs/<run>/run_log.jsonl into one summary. Cached on (mtime, size)."""
    f = RUNS / run / "run_log.jsonl"
    try:
        st = f.stat()
    except OSError:
        return None
    key = (st.st_mtime_ns, st.st_size)
    hit = _RUN_CACHE.get(run)
    if hit and hit[0] == key:
        return hit[1]
    start, steps, epochs, rounds, end = None, {}, {}, [], None
    kind = "other"
    with open(f, encoding="utf-8") as fh:
        for ln in fh:
            try:
                d = json.loads(ln)
            except Exception:
                continue
            ev = d.get("ev")
            if ev == "start":
                start, kind, end = d, "train", None        # a resume starts a new segment
            elif ev == "dpo_start":
                start, kind, end = d, "dpo", None
            elif ev == "raft_start":
                start, kind, end = d, "raft", None
            elif ev == "step":
                steps[d["step"]] = d
            elif ev == "epoch_end":
                epochs[d["epoch"]] = d
            elif ev == "round_end":
                rounds.append(d)
            elif ev in ("end", "dpo_end", "raft_end"):
                end = d
    start = start or {}
    ep_rows = [epochs[k] for k in sorted(epochs)]
    series = _downsample([[s, steps[s]["loss"]] for s in sorted(steps)])
    last = steps[max(steps)] if steps else None
    total_epochs = start.get("epochs") or start.get("rounds")
    prog = None
    if kind == "train" and last and start.get("total_steps"):
        left = start["total_steps"] - last["step"]
        ips = last.get("img_s") or 0
        prog = {"epoch": last["epoch"], "epochs": total_epochs, "step": last["step"],
                "total": start["total_steps"], "frac": last["step"] / start["total_steps"],
                "loss": last["loss"], "img_s": ips,
                "eta_s": left * start.get("batch", 128) / ips if ips else None}
    elif kind == "dpo" and total_epochs:
        e = last["epoch"] if last else 0
        prog = {"epoch": e, "epochs": total_epochs, "frac": e / total_epochs,
                "loss": last["loss"] if last else None}
    d = RUNS / run
    images = sorted(p.name for p in d.glob("*.png") if IMG_RE.match(p.name))
    ckpts = sorted((f"runs/{run}/{p.name}" for p in d.glob("ckpt_*.pt")))
    res = {"name": run, "kind": kind, "start": start, "epochs": ep_rows, "rounds": rounds,
           "series": series, "ended": end is not None, "end": end,
           "ended_at": st.st_mtime if end is not None else 0.0, "mtime": st.st_mtime,
           "progress": prog, "images": images, "ckpts": ckpts}
    _RUN_CACHE[run] = (key, res)
    return res


def run_status(run, jobs):
    if any(j["run"] == run["name"] and pid_alive(j.get("pid")) for j in jobs):
        return "running"
    if run["ended"]:
        return "finished"
    mine = [j for j in jobs if j["run"] == run["name"]]
    if mine and mine[-1]["started"] <= run["mtime"] + 5:
        return "stopped"                       # our own job wrote this log last, and it is dead
    if time.time() - run["mtime"] < 150:
        return "running"                       # started outside the UI, still writing its log
    return "stopped"


def run_summary(run, jobs):
    s, last = run["start"], (run["epochs"][-1] if run["epochs"] else {})
    out = {"name": run["name"], "kind": run["kind"], "status": run_status(run, jobs),
           "mtime": run["mtime"],
           # dpo logs a row per CHECK, not per epoch: its progress is the last row's epoch
           "epochs_done": (len(run["rounds"]) if run["kind"] == "raft" else
                           last.get("epoch", 0) if run["kind"] == "dpo" else len(run["epochs"])),
           "epochs": s.get("epochs") or s.get("rounds"), "n_ckpts": len(run["ckpts"]),
           "progress": run["progress"]}
    if run["kind"] == "train":
        out.update(size=s.get("size"), params=s.get("params"), loss=last.get("loss"),
                   spatial_attn=bool((s.get("model_cfg") or {}).get("spatial_attn")))
    elif run["kind"] == "dpo":
        out.update(base=str(s.get("base", "")).replace("\\", "/"), n_pairs=s.get("n_pairs"),
                   best_epoch=(run["end"] or {}).get("best_epoch"),
                   best_acc=(run["end"] or {}).get("best_acc"))
    elif run["kind"] == "raft":
        out.update(base=str(s.get("base", "")).replace("\\", "/"))
    return out


def all_runs():
    out = []
    if RUNS.exists():
        for d in sorted(RUNS.iterdir()):
            if d.is_dir() and not d.name.startswith("_"):
                r = parse_run(d.name)
                if r:
                    out.append(r)
    return out


# ------------------------------------------------------------------- endpoints --

_META = {}


@bp.get("/api/meta")
def api_meta():
    if not _META:
        t31 = _load("t31_meta", "31_train.py")
        _META["sizes"] = [{"size": k, "base_ch": v["base_ch"], "num_res": v["num_res"],
                           "batch": v["batch"], "lr": v["lr"]} for k, v in t31.SIZES.items()]
        n = 0
        for f in ("captions.jsonl", "captions_full.jsonl", "captions_azygod.jsonl"):
            try:
                with open(ROOT / "data" / f, "rb") as fh:
                    n += sum(1 for _ in fh)
            except OSError:
                pass
        _META["n_images"] = n
    return jsonify({**_META, "devices": gpus()})


@bp.get("/api/status")
def api_status():
    jobs = _jobs_read()
    views = [job_view(j) for j in jobs[-25:]]
    views.sort(key=lambda v: (v["state"] != "running", -v["started"]))
    return jsonify({"gpus": gpus(), "jobs": views, "now": time.time()})


@bp.get("/api/runs")
def api_runs():
    jobs = _jobs_read()
    rows = [run_summary(r, jobs) for r in all_runs()]
    rows.sort(key=lambda r: -r["mtime"])
    return jsonify({"runs": rows})


@bp.get("/api/runs/<run>")
def api_run(run):
    if not NAME_RE.match(run):
        abort(404)
    r = parse_run(run)
    if not r:
        abort(404)
    jobs = _jobs_read()
    job = next((j for j in reversed(jobs) if j["run"] == run), None)
    s = r["start"]
    cfg = {k: s[k] for k in ("size", "params", "epochs", "batch", "lr", "seed", "commit", "device",
                             "n_train", "steps_per_epoch", "total_steps", "resume", "model_cfg",
                             "base", "n_pairs", "n_train_pairs", "n_holdout_pairs", "n_prompts",
                             "beta", "ema", "shared_noise", "base_real_mse", "rounds", "k", "m") if k in s}
    if "base" in cfg:
        cfg["base"] = str(cfg["base"]).replace("\\", "/")
    return jsonify({**run_summary(r, jobs), "cfg": cfg, "rows": r["epochs"], "rounds": r["rounds"],
                    "series": r["series"], "images": r["images"], "ckpts": r["ckpts"],
                    "end": r["end"], "job": job["id"] if job else None})


@bp.get("/runs/<run>/<fname>")
def run_image(run, fname):
    if not NAME_RE.match(run) or not IMG_RE.match(fname):
        abort(404)
    p = RUNS / run / fname
    if not p.is_file():
        abort(404)
    return send_file(p, mimetype="image/png", max_age=30)


NOISE = ("UNEXPECTED", "LOAD REPORT", "Loading weights", "vision_model.", "logit_scale",
         "text_projection.weight", "visual_projection.weight", "Key ", "Notes:", "HF_TOKEN")


@bp.get("/api/jobs/<jid>/log")
def api_job_log(jid):
    job = next((j for j in _jobs_read() if j["id"] == jid), None)
    if not job:
        abort(404)
    p = JOBS_DIR / job["log"]
    try:
        with open(p, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 24000))
            txt = fh.read().decode("utf-8", "replace")
    except OSError:
        txt = ""
    lines = [l for l in txt.replace("\r", "\n").split("\n")
             if l.strip() and not any(n in l for n in NOISE) and not set(l.strip()) <= set("-+|")]
    return jsonify({"lines": lines[-120:], "state": job_state(job)})


@bp.get("/api/prefs")
def api_prefs():
    counts = {}
    if PREFS.exists():
        with open(PREFS, encoding="utf-8") as fh:
            for ln in fh:
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                c = counts.setdefault(d.get("ckpt", "?"), {"rounds": 0, "prompts": set()})
                c["rounds"] += 1
                c["prompts"].add(d.get("prompt"))
    return jsonify({"by_ckpt": {k: {"rounds": v["rounds"], "prompts": len(v["prompts"])}
                                for k, v in counts.items()}})


def _num(req, key, lo, hi, cast=float, default=None):
    v = req.get(key, default)
    if v in (None, ""):
        return default
    try:
        v = cast(v)
    except (TypeError, ValueError):
        raise Bad(f"{key} must be a number")
    if not lo <= v <= hi:
        raise Bad(f"{key} must be between {lo} and {hi}")
    return v


def _ckpt(path):
    path = str(path or "").replace("\\", "/")
    if not CKPT_RE.match(path) or not (ROOT / path).is_file():
        raise Bad("unknown checkpoint - reload the page to refresh the list")
    return path


@bp.post("/api/train/start")
def api_train_start():
    require_private()
    req = request.get_json() or {}
    t31 = _load("t31_sizes", "31_train.py")
    size = req.get("size")
    if size not in t31.SIZES:
        raise Bad("pick a model size")
    name = str(req.get("name") or size).strip()
    if not NAME_RE.match(name) or name.startswith(("dpo_", "raft_")):
        raise Bad("run name: letters, numbers, - and _ only (max 40), not starting with dpo_ or raft_")
    device = req.get("device")
    if not device_ok(device):
        raise Bad("pick a GPU")
    epochs = _num(req, "epochs", 1, 500, int, 15)
    args = ["scripts/31_train.py", "--size", size, "--epochs", epochs, "--name", name, "--device", device]
    resume = req.get("resume")
    has_ckpts = any((RUNS / name).glob("ckpt_ep*.pt"))
    if resume:
        resume = _ckpt(resume)
        m = re.search(r"ckpt_ep(\d+)\.pt$", resume)
        if not m:
            raise Bad("resume needs a training checkpoint (ckpt_epNN.pt)")
        if epochs <= int(m.group(1)):
            raise Bad(f"that checkpoint already finished epoch {int(m.group(1))} - set total epochs higher")
        args += ["--resume", resume]
    elif has_ckpts:
        raise Bad(f"runs/{name} already has checkpoints - choose a new run name, or resume from one of them")
    lr = _num(req, "lr", 1e-6, 1e-2)
    if lr:
        args += ["--lr", lr]
    batch = _num(req, "batch", 8, 4096, int)
    if batch:
        args += ["--batch", batch]
    seed = _num(req, "seed", 0, 2**32 - 1, int)
    if seed:
        args += ["--seed", seed]
    job = launch("train", name, name, device, args)
    return jsonify({"ok": True, "job": job_view(job)})


@bp.post("/api/dpo/start")
def api_dpo_start():
    require_private()
    req = request.get_json() or {}
    ckpt = _ckpt(req.get("ckpt"))
    name = str(req.get("name") or "").strip()
    if not NAME_RE.match(name):
        raise Bad("run name: letters, numbers, - and _ only (max 40)")
    if (RUNS / f"dpo_{name}").exists():
        raise Bad(f"runs/dpo_{name} already exists - choose a new name")
    device = req.get("device")
    if not device_ok(device):
        raise Bad("pick a GPU")
    rounds = 0
    if PREFS.exists():
        with open(PREFS, encoding="utf-8") as fh:
            for ln in fh:
                try:
                    rounds += json.loads(ln).get("ckpt") == ckpt
                except Exception:
                    pass
    if rounds < 2:
        raise Bad(f"only {rounds} rounds are ranked against this model - rank more in the Tourney first")
    args = ["scripts/34_dpo.py", "--ckpt", ckpt, "--name", name, "--device", device,
            "--epochs", _num(req, "epochs", 1, 500, int, 20),
            "--beta", _num(req, "beta", 1, 100000, float, 2000.0),
            "--lr", _num(req, "lr", 1e-7, 1e-3, float, 5e-5),
            "--holdout", _num(req, "holdout", 0.0, 0.5, float, 0.15),
            "--eval-every", _num(req, "eval_every", 1, 100, int, 5)]
    job = launch("dpo", name, f"dpo_{name}", device, args)
    return jsonify({"ok": True, "job": job_view(job)})


@bp.post("/api/jobs/<jid>/stop")
def api_job_stop(jid):
    require_private()
    with LOCK:
        jobs = _jobs_read()
        job = next((j for j in jobs if j["id"] == jid), None)
        if not job:
            abort(404)
        if pid_alive(job.get("pid")):
            kill_tree(job["pid"])
            job["stopped"] = True
            _jobs_write(jobs)
            time.sleep(0.6)
    return jsonify({"ok": True, "state": job_state(job)})
