"""Run a list of otofl2.py jobs on every visible GPU, within a wall-clock budget.

jobs.txt: one job per line, "name|arguments". Results go to res/<name>.json and logs to logs/<name>.log.
Jobs already finished are skipped, so the same list can be resubmitted after an interruption.
No job is started that is not expected to finish before the budget; running jobs are stopped at the
hard limit; finally everything is zipped into results_<tag>.zip.

Usage: python run_jobs2.py WORKDIR JOBS TAG [budget_hours=11.0] [per_gpu=3]
"""
import os, sys, time, json, queue, threading, subprocess, zipfile, glob
W, JOBS, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
BUDGET = float(sys.argv[4]) * 3600 if len(sys.argv) > 4 else 11.0 * 3600
PER_GPU = int(sys.argv[5]) if len(sys.argv) > 5 else 3
HARD = BUDGET + 0.35 * 3600
T0 = time.time()
import torch
ngpu = max(1, torch.cuda.device_count())
jobs = [l.split("|", 1) for l in open(JOBS).read().splitlines() if l.strip() and not l.startswith("#")]
q = queue.Queue()
for j in jobs:
    q.put(j)
durations, status, procs = [], {}, set()
INIT_EST = float(sys.argv[6]) if len(sys.argv) > 6 else 1800.0  # assumed job length (s) until the first job finishes
lock = threading.Lock()


def expected():
    with lock:
        return (sorted(durations)[int(0.9 * (len(durations) - 1))] if durations else INIT_EST) * 1.15


def worker(g):
    while True:
        try:
            name, args = q.get_nowait()
        except queue.Empty:
            return
        out = f"{W}/res/{name}.json"
        if os.path.exists(out):
            status[name] = "cached"; continue
        if time.time() - T0 + expected() > BUDGET:
            status[name] = "skipped_budget"; continue
        os.makedirs(os.path.dirname(out), exist_ok=True); os.makedirs(os.path.dirname(f"{W}/logs/{name}"), exist_ok=True)
        cmd = ["python", f"{W}/otofl2.py", "--cache", f"{W}/cache", "--out", out] + args.split()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=W)
        t = time.time()
        with open(f"{W}/logs/{name}.log", "w") as lf:
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=W)
            with lock:
                procs.add(p)
            while p.poll() is None:
                if time.time() - T0 > HARD:
                    p.kill(); break
                time.sleep(5)
            with lock:
                procs.discard(p)
        ok = os.path.exists(out)
        status[name] = "ok" if ok else "failed"
        if ok:
            with lock:
                durations.append(time.time() - t)
        print(f"[gpu{g}] {name} {time.time()-t:.0f}s {status[name]} elapsed={(time.time()-T0)/3600:.2f}h left~{q.qsize()}", flush=True)


ths = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu) for _ in range(PER_GPU)]
[t.start() for t in ths]; [t.join() for t in ths]
summary = dict(tag=TAG, n_jobs=len(jobs), counts={s: list(status.values()).count(s) for s in set(status.values())},
               status=status, hours=(time.time() - T0) / 3600, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
json.dump(summary, open(f"{W}/summary_{TAG}.json", "w"), indent=1)
with zipfile.ZipFile(f"{W}/results_{TAG}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{W}/res/**/*.json", recursive=True) + glob.glob(f"{W}/logs/**/*.log", recursive=True):
        z.write(f, os.path.relpath(f, W))
    z.write(f"{W}/summary_{TAG}.json", f"summary_{TAG}.json")
    if os.path.exists(f"{W}/cache/index.json"):
        z.write(f"{W}/cache/index.json", "cache_index.json")
print("ALL DONE", json.dumps(summary["counts"]), flush=True)
