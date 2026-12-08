"""Stage-3 configuration and checkpoint selection (PROTOCOL_v3_addendum.md), validation data only.

Same rule as select_v2.py: maximise the mean pooled validation macro-F1 over the five fold-0 seeds;
ties go to fewer local epochs, an earlier checkpoint, then a lower learning rate. Test data are not read.

Keys:
  <scen>/<method>          from v3/grid/<scen>/<method>/*   (SiloBN, FedAvg-GN, FedRS, shared-class, DINOv2)
  dp/<method>/<eps|clip>   from v3/dp/...
  edge/<scen>/<method>     v2 grid of the cell plus the v3 grid-edge runs (sensitivity: would selection change?)
  long/<scen>/<method>     80-round runs at the v2 configuration (checkpoint chosen among rounds 10..80)

Usage: python select_v3.py STAGE1_RES STAGE3_RES OUT_JSON
"""
import sys, os, json, glob, re
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score

R1, R3, OUT = sys.argv[1:4]
OWN = {"fedprox": ["mu"], "otofl": ["mu", "lam"], "ditto": ["ditto_lam"]}
scores = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
info = {}


def add(key, f):
    m = re.match(r"(?:(.*)_)?s(\d+)$", os.path.basename(f)[:-5])
    name, seed = (m.group(1) or "base"), int(m.group(2))
    d = json.load(open(f)); a = d["args"]
    cfg = (a["local_epochs"], a["lr"], tuple((k, a[k]) for k in OWN.get(a["method"], [])))
    info[(key, cfg)] = dict(lr=a["lr"], E=a["local_epochs"], extra={k: v for k, v in cfg[2]}, name=name, model=a["model"],
                            method=a["method"], rounds=a["rounds"])
    y = np.array(d["labels_all"])
    for ck in d["ckpts"]:
        if ck["val_ids"]:
            vi = np.array(ck["val_ids"]); p = np.array(ck["val_probs"]).argmax(1)
            scores[key][cfg][seed][ck["round"]] = f1_score(y[vi], p, average="macro", labels=np.unique(y[vi]))


for f in glob.glob(f"{R3}/v3/grid/*/*/*.json"):
    s, m = f.split("/")[-3:-1]
    add(f"{s}/{m}", f)
for f in glob.glob(f"{R3}/v3/dp/*/*.json"):
    m = f.split("/")[-2]; tag = os.path.basename(f).split("_")[0]
    add(f"dp/{m}/{tag}", f)
for f in glob.glob(f"{R3}/v3/edge/*/*/*.json"):
    s, m = f.split("/")[-3:-1]
    add(f"edge/{s}/{m}", f)
for key in list({k for k in scores if k.startswith("edge/")}):
    _, s, m = key.split("/")
    for f in glob.glob(f"{R1}/v2/fenet5/{s}/{m}/*.json"):
        add(key, f)
for f in glob.glob(f"{R3}/v3/long/*/*/*.json"):
    s, m = f.split("/")[-3:-1]
    add(f"long/{s}/{m}", f)

sel, rows = {}, []
for key, cfgs in sorted(scores.items()):
    best = None; nseeds = max(len(v) for v in cfgs.values())
    for cfg, seeds in cfgs.items():
        rounds = sorted(set.intersection(*[set(v) for v in seeds.values()]))
        for rd in rounds:
            vals = [seeds[s][rd] for s in seeds]; mean = float(np.mean(vals))
            rows.append([key, info[(key, cfg)]["name"], rd, len(vals), round(mean, 5)])
            if len(vals) < nseeds:
                continue
            order = (-round(mean, 6), cfg[0], rd, cfg[1])
            if best is None or order < best[0]:
                best = (order, cfg, rd, mean, len(vals))
    if best:
        _, cfg, rd, mean, n = best
        sel[key] = dict(**info[(key, cfg)], round=rd, val_f1=mean, n_seeds=n)
json.dump(sel, open(OUT, "w"), indent=1)
with open(OUT.replace(".json", "_log.csv"), "w") as fh:
    fh.write("key,config,round,n_seeds,mean_val_macroF1\n")
    fh.writelines(",".join(map(str, r)) + "\n" for r in rows)
for k, v in sel.items():
    print(f"{k:26s} {v['name']:22s} round={v['round']:3d} valF1={v['val_f1']:.4f} n={v['n_seeds']}")
