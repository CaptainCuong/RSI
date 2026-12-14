"""Local web viewer for eval generations (outputs/eval/**/<bench>/test_*.jsonl).

Usage:
    python analysis/answer_viewer/server.py [--port 8765] [--host 127.0.0.1]
Then open http://localhost:8765 (forward the port in VS Code if remote).

Files are indexed lazily (byte offset of each line + small per-question
summary), so a single question's full responses are read with one seek.
"""
import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
EVAL_ROOT = HERE.parent.parent / "outputs" / "eval"

# model key -> (label, directory pattern). Steps are discovered on disk.
MODELS = {
    "base": ("Qwen3-0.6B (base)", "Qwen/Qwen3-0.6B"),
    "hient50": ("OPSD high-entropy 50%", "opsd_hient50_0.6b"),
    "loent50": ("OPSD low-entropy 50%", "opsd_loent50_0.6b"),
}
STEP_RE = re.compile(r"global_step_(\d+)$")


def discover():
    """Return {run_id: {model, label, step, dir}}; run_id = model or model@step."""
    runs = {}
    for key, (label, sub) in MODELS.items():
        root = EVAL_ROOT / sub
        if not root.is_dir():
            continue
        if (root / "metrics_test_t0.7_n8.json").exists() or any(
            p.is_dir() and not STEP_RE.match(p.name) for p in root.iterdir()
        ):
            runs[key] = {"model": key, "label": label, "step": None, "dir": root}
        for p in sorted(root.iterdir()):
            m = STEP_RE.match(p.name)
            hf = p / "actor" / "huggingface"
            if m and hf.is_dir():
                step = int(m.group(1))
                runs[f"{key}@{step}"] = {"model": key, "label": label, "step": step, "dir": hf}
    return runs


RUNS = discover()
_cache = {}
_lock = threading.Lock()


def bench_file(run_id, bench):
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", bench):
        return None
    d = RUNS[run_id]["dir"] / bench
    if not d.is_dir():
        return None
    files = sorted(d.glob("test_*.jsonl"))
    return files[0] if files else None


def index_file(path):
    """Per line: offset + summary fields (no full responses)."""
    out = {}
    with open(path, "rb") as f:
        off = 0
        for line in f:
            if line.strip():
                r = json.loads(line)
                corr = r.get("answers_correctness") or []
                out[r["idx"]] = {
                    "off": off,
                    "len": len(line),
                    "q": r.get("question", "")[:200],
                    "gold": r.get("gold_answer", ""),
                    "n": len(corr),
                    "k": sum(bool(c) for c in corr),
                    "trunc": sum(fr == "length" for fr in r.get("finish_reasons") or []),
                }
            off += len(line)
    return out


def get_index(run_id, bench):
    key = (run_id, bench)
    with _lock:
        if key in _cache:
            return _cache[key]
    path = bench_file(run_id, bench)
    idx = index_file(path) if path else None
    with _lock:
        _cache[key] = (path, idx)
    return _cache[key]


def metrics(run_id):
    p = RUNS[run_id]["dir"] / "metrics_test_t0.7_n8.json"
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def api_runs(_q):
    benches = set()
    out = []
    for rid, r in RUNS.items():
        bs = sorted(p.name for p in r["dir"].iterdir() if p.is_dir() and bench_file(rid, p.name))
        benches.update(bs)
        out.append({"id": rid, "model": r["model"], "label": r["label"], "step": r["step"],
                    "benches": bs, "metrics": metrics(rid)})
    order = ["math", "aime", "amc", "minerva", "gpqa"]
    return {"runs": out, "models": {k: v[0] for k, v in MODELS.items()},
            "benches": sorted(benches, key=lambda b: (order.index(b) if b in order else 99, b))}


def api_summary(q):
    bench = q["bench"][0]
    run_ids = [r for r in q.get("runs", [""])[0].split(",") if r in RUNS]
    with ThreadPoolExecutor(max_workers=min(8, len(run_ids) or 1)) as ex:
        results = list(ex.map(lambda r: get_index(r, bench), run_ids))
    questions = {}
    per_run = {}
    for rid, (_, idx) in zip(run_ids, results):
        if idx is None:
            continue
        per_run[rid] = {i: [v["k"], v["n"], v["trunc"]] for i, v in idx.items()}
        for i, v in idx.items():
            questions.setdefault(i, {"idx": i, "q": v["q"], "gold": v["gold"]})
    return {"questions": [questions[i] for i in sorted(questions)], "per_run": per_run}


def api_question(q):
    bench, i, rid = q["bench"][0], int(q["idx"][0]), q["run"][0]
    if rid not in RUNS:
        return {"error": "unknown run"}
    path, idx = get_index(rid, bench)
    if not idx or i not in idx:
        return {"error": "missing"}
    with open(path, "rb") as f:
        f.seek(idx[i]["off"])
        return json.loads(f.read(idx[i]["len"]))


ROUTES = {"/api/runs": api_runs, "/api/summary": api_summary, "/api/question": api_question}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                body, ctype = (HERE / "index.html").read_bytes(), "text/html; charset=utf-8"
            elif u.path in ROUTES:
                body = json.dumps(ROUTES[u.path](parse_qs(u.query))).encode()
                ctype = "application/json"
            else:
                self.send_error(404)
                return
        except (KeyError, ValueError) as e:
            self.send_error(400, str(e))
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if os.environ.get("VIEWER_LOG"):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"Found {len(RUNS)} runs under {EVAL_ROOT}")
    print(f"Serving on http://{a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
