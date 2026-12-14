"""Measure app.py memory (Private Bytes / Working Set / threads) at startup, during and after analysis.

Runs a private copy of the server on its own port and results folder, so a live instance on the
configured port and its runs/ folder are never touched.

    python scripts/mem_probe.py drive --label before --idle-s 360
        Start the server, sample memory every 0.5 s, record "startup" once the UI answers, run the
        analysis suite (SUITE below) through JobManager exactly like the Run buttons, then stay idle
        for --idle-s seconds. Writes <out>/<label>/{timeline.csv, summary.json, hashes.json, server.log}.

    python scripts/mem_probe.py imports
        Private Bytes / Working Set added by each heavy import, then by `import app`, then by CUDA init.

    python -X importtime scripts/mem_probe.py imports 2> importtime.txt
        Same, plus CPython's per-module import timing.

    python scripts/mem_probe.py compare <dirA> <dirB>
        Compare two runs' output hashes (CSVs, PNGs, settings JSON and ZIP member contents).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MB = 1024 * 1024

# (tab prefix, profile, [(file relative to ROOT, cell type)]) - every analysis and both profiles.
SUITE = [
    ("counting", "dhcl8881", [("liver/1/1_neutrophil green.tif", "neutrophil"),
                              ("liver/1/1_macrophage red.tif", "macrophage")]),
    ("boundary", "dhcl8881", [("liver1/1.jpg", None), ("liver1/2.jpg", None)]),
    ("combined", "dhcl8881", [("liver/1/1_channel_mix.tif", None), ("liver/3/3_channel mix.tif", None)]),
    ("cell_ratio", "dhcl8881", [("cell/test/test.jpg", None)]),
    ("cell_ratio", "cpsam-v1", [("cell/4/4_channel_mix.tif", None), ("cell/5/5_channel_mix.tif", None),
                                ("cell/6/6_channel_mix.tif", None)]),
]
NO_MODEL_TABS = ("counting", "boundary", "combined")  # analyses without a neural network


def mem(proc):
    """(private MB, working set MB, threads) of a psutil.Process."""
    mi = proc.memory_info()
    private = getattr(mi, "private", mi.vms)  # Windows: PrivateUsage; elsewhere fall back to VMS
    wset = getattr(mi, "wset", mi.rss)
    return round(private / MB, 1), round(wset / MB, 1), proc.num_threads()


def tree_mem(proc):
    """mem() summed over proc and its child processes (the model worker), plus the children's share."""
    import psutil
    total, kids = list(mem(proc)), [0.0, 0.0, 0]
    for c in proc.children(recursive=True):
        try:
            m = mem(c)
        except psutil.Error:
            continue
        for i in range(3):
            total[i] += m[i]
            kids[i] += m[i]
    return round(total[0], 1), round(total[1], 1), total[2], round(kids[0], 1), round(kids[1], 1)


def env_like_start_bat():
    env = dict(os.environ)
    env.setdefault("CELLPOSE_LOCAL_MODELS_PATH", str(ROOT / "models"))
    env.setdefault("HF_HOME", str(ROOT / ".hf"))
    return env


def patch_config(port, results_dir, idle_unload_s=None):
    """Point the app at a private port / results folder before app.py is imported."""
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import config
    app_cfg = config.get_config()["app"]
    app_cfg["server_port"] = port
    app_cfg["server_name"] = "127.0.0.1"
    app_cfg["results_dir"] = str(results_dir)
    if idle_unload_s is not None:
        app_cfg["model_idle_unload_s"] = idle_unload_s


# --------------------------------------------------------------------------------------------- serve
def serve(args):
    patch_config(args.port, args.results_dir, args.idle_unload_s)
    work = Path(args.work)
    # Run app.py's own __main__ block, its launch() returning instead of blocking the main thread. Nothing else
    # is imported first, so app.py's import order (e.g. env set before numpy) is what gets measured.
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert src.count("    app.launch(\n") == 1
    src = src.replace("    app.launch(\n", "    app.launch(prevent_thread_lock=True,\n")
    g = {"__name__": "__main__", "__file__": str(ROOT / "app.py")}
    exec(compile(src, str(ROOT / "app.py"), "exec"), g)
    (work / "ready").write_text("1")
    while not (work / "trigger").exists():
        time.sleep(0.2)
    suite = SUITE if args.suite == "full" else [c for c in SUITE if c[0] in NO_MODEL_TABS]
    results = run_suite(g, suite)
    results["_torch_loaded_in_server"] = "torch" in sys.modules
    (work / "hashes.json").write_text(json.dumps(results, indent=1))
    (work / "done").write_text("1")
    while not (work / "stop").exists():  # idle: the driver keeps sampling
        time.sleep(0.5)


def run_suite(g, suite):
    jm, out = g["JOB_MANAGER"], {}
    for prefix, profile, files in suite:
        tab = next(t for t in g["TABS"] if t["prefix"] == prefix)
        names = g["offered"](tab["analyses"])
        cfgs = {a: dict(g["profile_config"](profile, a)) for a in tab["analyses"]}
        preset = g["DEFAULT_PRESET"]

        if "tab_job" in g:  # the Run buttons' own dispatch (in-process or model worker process)
            worker = g["tab_job"](tab, names, "en", profile, {}, cfgs, preset)
        else:  # app.py before the model worker existed
            def worker(run_dir, staged, is_cancelled, on_progress, tab=tab, names=names, profile=profile, cfgs=cfgs):
                return g["_execute_tab_run"](tab, names, "en", profile, {}, cfgs, preset, run_dir, staged,
                                             is_cancelled, on_progress)

        jobs = [(str(ROOT / f), ct) for f, ct in files]
        t0 = time.time()
        rid = jm.submit(prefix, profile, jobs, worker, metadata={"preset": preset})
        while (jm.get_status(rid) or {}).get("status") not in ("done", "failed", "cancelled"):
            time.sleep(0.2)
        st = jm.get_status(rid)
        loaded = jm.load_outputs(rid, "en", g["localize_columns"])  # what the UI does to show the results
        del loaded
        key = f"{prefix}:{profile}"
        out[key] = {"status": st["status"], "error": st.get("error"), "seconds": round(time.time() - t0, 1),
                    "files": hash_run(Path(jm.store.run_dir(rid)))}
        print(f"[mem_probe] {key}: {st['status']} in {out[key]['seconds']} s", flush=True)
    return out


def hash_run(run_dir):
    hashes = {}
    for p in sorted(run_dir.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as zf:
                for n in sorted(zf.namelist()):
                    hashes[f"{p.name}!{n}"] = hashlib.sha256(zf.read(n)).hexdigest()
        else:
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


# --------------------------------------------------------------------------------------------- drive
def drive(args):
    import psutil
    out = Path(args.out) / args.label
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="memprobe_"))
    results_dir = work / "runs"
    cmd = [sys.executable, str(Path(__file__).resolve()), "serve", "--port", str(args.port),
           "--work", str(work), "--results-dir", str(results_dir)]
    if args.idle_unload_s is not None:
        cmd += ["--idle-unload-s", str(args.idle_unload_s)]
    cmd += ["--suite", args.suite]
    log = open(out / "server.log", "w", encoding="utf-8")
    child = subprocess.Popen(cmd, cwd=ROOT, env=env_like_start_bat(), stdout=log, stderr=subprocess.STDOUT)
    # A venv's Scripts\python.exe on Windows can be a launcher that runs the real interpreter as a child:
    # measure the process that actually runs the server (the launcher's only/last descendant).
    launcher = psutil.Process(child.pid)
    time.sleep(2)
    descendants = launcher.children(recursive=True)
    proc = descendants[-1] if descendants else launcher
    print(f"measuring pid {proc.pid} ({proc.exe()})", flush=True)
    rows, marks, t_start = [], {}, time.time()
    phase = "launch"

    def sample():
        p, w, n, kp, kw = tree_mem(proc)
        rows.append((round(time.time() - t_start, 1), phase, p, w, n, kp, kw))
        return p, w, n, kp, kw

    def wait(cond, timeout):
        end = time.time() + timeout
        while not cond():
            if child.poll() is not None:
                raise SystemExit(f"server exited early, see {out / 'server.log'}")
            if time.time() > end:
                raise SystemExit("timed out")
            sample()
            time.sleep(0.5)

    def http_ok():
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{args.port}/config", timeout=2).read()
            return True
        except Exception:
            return False

    try:
        wait(lambda: (work / "ready").exists() and http_ok(), 600)
        marks["ready_s"] = round(time.time() - t_start, 1)
        urllib.request.urlopen(f"http://127.0.0.1:{args.port}/", timeout=10).read()  # a browser opening the page
        phase = "startup"
        settle = time.time() + args.settle_s
        wait(lambda: time.time() > settle, args.settle_s + 5)
        marks["startup"] = sample()

        phase = "analysis"
        (work / "trigger").write_text("1")
        wait(lambda: (work / "done").exists(), 3600)
        marks["analysis_end"] = sample()
        analysis_rows = [r for r in rows if r[1] == "analysis"]
        marks["analysis_peak_private"] = max(r[2] for r in analysis_rows)
        marks["analysis_peak_wset"] = max(r[3] for r in analysis_rows)
        marks["analysis_peak_threads"] = max(r[4] for r in analysis_rows)

        phase = "idle"
        t_idle = time.time()
        checkpoints = sorted(set(args.checkpoints + [args.idle_s]))
        for cp in checkpoints:
            wait(lambda cp=cp: time.time() - t_idle >= cp, cp + 10)
            marks[f"idle_{cp}s"] = sample()
    finally:
        (work / "stop").write_text("1")
        try:
            child.terminate()
            child.wait(10)
        except Exception:
            child.kill()
        log.close()
        with open(out / "timeline.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "phase", "private_mb", "wset_mb", "threads", "worker_private_mb", "worker_wset_mb"])
            w.writerows(rows)
        (out / "summary.json").write_text(json.dumps(marks, indent=1))
        if (work / "hashes.json").exists():
            (out / "hashes.json").write_text((work / "hashes.json").read_text())
    print(json.dumps(marks, indent=1))


# --------------------------------------------------------------------------------------------- imports
def imports(args):
    import psutil
    work = Path(tempfile.mkdtemp(prefix="memprobe_imp_"))
    patch_config(args.port, work / "runs")
    proc = psutil.Process()
    rows = [("python", *mem(proc))]

    def step(name, fn):
        fn()
        rows.append((name, *mem(proc)))

    if not args.app_only:
        step("numpy", lambda: __import__("numpy"))
        step("cv2", lambda: __import__("cv2"))
        step("pandas", lambda: __import__("pandas"))
        step("PIL.Image", lambda: __import__("PIL.Image"))
        step("torch", lambda: __import__("torch"))
        step("gradio", lambda: __import__("gradio"))
    step("import app (rest)", lambda: __import__("app"))
    torch_loaded = "torch" in sys.modules
    rows.append(("[torch imported after app?]", torch_loaded, "", ""))
    if args.cuda:
        import torch
        step("torch.cuda.is_available()", torch.cuda.is_available)
        step("torch.cuda.get_device_name(0)", lambda: torch.cuda.get_device_name(0))
        step("cuda tensor alloc (context)", lambda: torch.zeros(1, device="cuda"))
    prev = None
    print(f"{'step':34s} {'private':>9s} {'Δprivate':>9s} {'wset':>8s} {'Δwset':>8s} threads")
    for name, p, w, n in rows:
        if isinstance(p, bool):
            print(f"{name:34s} {p}")
            continue
        dp = p - prev[0] if prev else 0
        dw = w - prev[1] if prev else 0
        print(f"{name:34s} {p:9.1f} {dp:+9.1f} {w:8.1f} {dw:+8.1f} {n}")
        prev = (p, w)


# --------------------------------------------------------------------------------------------- compare
def compare(args):
    a = json.loads((Path(args.a) / "hashes.json").read_text())
    b = json.loads((Path(args.b) / "hashes.json").read_text())
    same = True
    for key in sorted(k for k in set(a) | set(b) if not k.startswith("_")):
        fa, fb = a.get(key, {}).get("files", {}), b.get(key, {}).get("files", {})
        # run-specific names: ZIP/CSV prefixes are per tab, so file names are stable across runs
        diff = sorted(n for n in set(fa) | set(fb) if fa.get(n) != fb.get(n))
        status = (a.get(key, {}).get("status"), b.get(key, {}).get("status"))
        ok = not diff and status[0] == status[1] == "done"
        same &= ok
        print(f"{'OK  ' if ok else 'DIFF'} {key}: {len(fa)} files, status {status}"
              + (f", differing: {diff[:10]}{' ...' if len(diff) > 10 else ''}" if diff else ""))
    print("ALL IDENTICAL" if same else "OUTPUTS DIFFER")
    return 0 if same else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--results-dir", required=True)
    s.add_argument("--idle-unload-s", type=float)
    s.add_argument("--suite", choices=("full", "nomodel"), default="full")
    d = sub.add_parser("drive")
    d.add_argument("--label", required=True)
    d.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "mem_probe"))
    d.add_argument("--port", type=int, default=7871)
    d.add_argument("--settle-s", type=float, default=15)
    d.add_argument("--idle-s", type=float, default=300, help="idle sample taken this long after the analysis")
    d.add_argument("--checkpoints", type=float, nargs="*", default=[30, 120])
    d.add_argument("--idle-unload-s", type=float, help="override app.model_idle_unload_s")
    d.add_argument("--suite", choices=("full", "nomodel"), default="full",
                   help="nomodel: only counting/boundary/combined (no neural network)")
    i = sub.add_parser("imports")
    i.add_argument("--port", type=int, default=7872)
    i.add_argument("--cuda", action="store_true", help="also measure CUDA initialisation")
    i.add_argument("--app-only", action="store_true", help="only `import app`, no per-library steps")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    sys.exit({"serve": serve, "drive": drive, "imports": imports, "compare": compare}[args.cmd](args))


if __name__ == "__main__":
    main()
