"""Stage-4 configuration and checkpoint selection (round-3 review additions), validation data only.

Same rule as select_v2.py / select_v3.py: maximise the mean pooled validation macro-F1 over the five fold-0
seeds; ties go to fewer local epochs, an earlier checkpoint, then a lower learning rate. Test data are not read.

Keys (all fold 0):
  dp/<method>/<C0.1|C1|C10|noclip>   clipping-only arms (C1 pools the v3 clip runs, lr 0.05-0.2, with v4 lr 0.4-0.8)
  ft/S1          FedAvg + local fine-tuning (fine-tuning learning rate selected)
  fedavgm/S1     FedAvg with server momentum 0.9
  gn/S1/local, gn/central    GroupNorm backbone trained locally / centrally
  e5r80/S1/fedavg            FedAvg, E=5, 80 rounds (checkpoint chosen among rounds 10..80)

Usage: python select_v4.py STAGE3_RES STAGE4_RES OUT_JSON
"""
import sys, os, json, glob, re
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score

R3, R4, OUT = sys.argv[1:4]
OWN = {"fedavg_ft": ["ft_lr", "ft_epochs"], "fedavgm": ["server_mom"]}
scores = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
info = {}


def add(key, f):
    m = re.match(r"(?:(.*)_)?s(\d+)$", os.path.basename(f)[:-5])
    name, seed = (m.group(1) or "base"), int(m.group(2))
    d = json.load(open(f)); a = d["args"]
    cfg = (a["local_epochs"], a["lr"], a.get("dp_clip") if a.get("dp_clip_only") else None,
           tuple((k, a.get(k)) for k in OWN.get(a["method"], [])))
    info[(key, cfg)] = dict(lr=a["lr"], E=a["local_epochs"], extra={k: v for k, v in cfg[3]}, name=name, model=a["model"],
                            method=a["method"], rounds=a["rounds"], dir=os.path.dirname(f).split("/res/")[-1])
    y = np.array(d["labels_all"])
    for ck in d["ckpts"]:
        if ck["val_ids"]:
            vi = np.array(ck["val_ids"]); p = np.array(ck["val_probs"]).argmax(1)
            scores[key][cfg][seed][ck["round"]] = f1_score(y[vi], p, average="macro", labels=np.unique(y[vi]))


for f in glob.glob(f"{R4}/v4/dp/*/*.json"):
    m = f.split("/")[-2]; tag = os.path.basename(f).split("_")[0]
    add(f"dp/{m}/{tag}", f)
for m in ("fedavg", "local"):
    for f in glob.glob(f"{R3}/v3/dp/{m}/clip_*.json"):
        add(f"dp/{m}/C1", f)
for sub, key in (("ft/S1", "ft/S1"), ("fedavgm/S1", "fedavgm/S1"), ("gn/S1/local", "gn/S1/local"), ("gn/central", "gn/central"),
                 ("e5r80/S1/fedavg", "e5r80/S1/fedavg")):
    for f in glob.glob(f"{R4}/v4/{sub}/*.json"):
        add(key, f)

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
    print(f"{k:22s} {v['dir']:22s} {v['name']:18s} round={v['round']:3d} valF1={v['val_f1']:.4f} n={v['n_seeds']}")
