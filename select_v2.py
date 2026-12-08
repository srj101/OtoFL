"""Configuration and checkpoint selection for v2 (PROTOCOL_v2.md section 4), from validation data only.

For each experiment key (backbone/scenario/method, or dp/method/epsilon) it averages the pooled
validation macro-F1 over seeds for every (configuration, checkpoint) and keeps the best; ties go to
fewer local epochs, an earlier checkpoint, then a lower learning rate. Test predictions are not read.

Usage: python select_v2.py RESULTS_DIR OUT_JSON [OUT_LOG_CSV]
"""
import sys, os, json, glob, re
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score

R, OUT = sys.argv[1], sys.argv[2]
LOG = sys.argv[3] if len(sys.argv) > 3 else OUT.replace(".json", "_log.csv")

scores = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))   # key -> cfg -> seed -> {round: f1}
cfg_info = {}
for f in sorted(glob.glob(os.path.join(R, "v2", "**", "*.json"), recursive=True)):
    rel = os.path.relpath(f, os.path.join(R, "v2"))[:-5]
    parts = rel.split("/")
    if parts[0] == "siteid":
        continue
    m = re.match(r"(.*)_s(\d+)$", parts[-1])
    cfg_name, seed = m.group(1), int(m.group(2))
    d = json.load(open(f))
    a = d["args"]
    if parts[0] == "dp":
        key = f"dp/{parts[1]}/eps{a['dp_eps']:g}"
    else:
        key = "/".join(parts[:-1])
    own = {"fedprox": ["mu"], "otofl": ["mu", "lam"], "ditto": ["ditto_lam"]}.get(a["method"], [])
    cfg = (a["local_epochs"], a["lr"], tuple((k, a[k]) for k in own))
    cfg_info[(key, cfg)] = dict(lr=a["lr"], E=a["local_epochs"], extra={k: v for k, v in cfg[2]}, name=cfg_name)
    y = np.array(d["labels_all"])
    for ck in d["ckpts"]:
        if not ck["val_ids"]:
            continue
        vi = np.array(ck["val_ids"]); p = np.array(ck["val_probs"]).argmax(1)
        scores[key][cfg][seed][ck["round"]] = f1_score(y[vi], p, average="macro", labels=np.unique(y[vi]))

selected, rows = {}, []
for key, cfgs in sorted(scores.items()):
    best = None
    nseeds = max(len(s) for s in cfgs.values())
    for cfg, seeds in cfgs.items():
        rounds = sorted(set.intersection(*[set(v) for v in seeds.values()]))
        for rd in rounds:
            vals = [seeds[s][rd] for s in seeds]
            mean = float(np.mean(vals))
            rows.append([key, cfg_info[(key, cfg)]["name"], rd, len(vals), round(mean, 5)])
            if len(vals) < nseeds:
                continue  # a configuration with missing seeds cannot be selected
            order = (-round(mean, 6), cfg[0], rd, cfg[1])
            if best is None or order < best[0]:
                best = (order, cfg, rd, mean, len(vals))
    if best:
        _, cfg, rd, mean, n = best
        selected[key] = dict(**cfg_info[(key, cfg)], round=rd, val_f1=mean, n_seeds=n)
json.dump(selected, open(OUT, "w"), indent=1)
with open(LOG, "w") as f:
    f.write("key,config,round,n_seeds,mean_val_macroF1\n")
    for r in rows:
        f.write(",".join(map(str, r)) + "\n")
print(len(selected), "keys selected")
for k, v in selected.items():
    print(f"{k:28s} lr={v['lr']} E={v['E']} {v['extra']} round={v['round']} valF1={v['val_f1']:.4f} n={v['n_seeds']}")
