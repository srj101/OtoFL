"""Stage-5 selection (optional runs requested in the round-4 review), validation data only.
Same rule as select_v2/v3/v4: maximise the mean pooled validation macro-F1 over the five fold-0 seeds; ties go
to fewer local epochs, an earlier checkpoint, then a lower learning rate. Test data are not read.
Every stage-4 key is selected again here over the stage-4 runs plus the stage-5 runs for the same key:
  dp/<method>/<C0.1|C1>   clipping-only arms, learning rates 0.1-0.8 (v3/v4) plus 1.6 and 3.2 (v5)
  dp/<method>/<C10|noclip>  as select_v4 (no new runs)
  dpc10/<method>          DP-SGD at epsilon 8 with clipping norm 10 (v5)
  ft/S1                   FedAvg + local fine-tuning: v4 runs (fine-tuning lr 0.001, 0.003; 1 epoch) and the v5 grid
                          (1 or 5 epochs; lr 1e-4 to 1e-3; whole network, head only, or restricted softmax);
                          the fine-tuning variant is selected together with the checkpoint
  centralft               pooled model + per-site fine-tuning (variant selected together with the checkpoint)
  fedavgm/S1              FedAvgM: v4 (server momentum 0.9) plus v5 (lr 0.03; momentum 0.5; server lr 0.3)
  gn/S1/local, gn/central, e5r80/S1/fedavg  as select_v4 (no new runs)
Usage: python select_v5.py STAGE3_RES STAGE4_RES STAGE5_RES OUT_JSON
"""
import sys, os, json, glob, re
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score

R3, R4, R5, OUT = sys.argv[1:5]
OWN = {"fedavg_ft": ["ft_lr", "ft_epochs"], "central_ft": ["ft_lr", "ft_epochs"], "fedavgm": ["server_mom", "server_lr"]}
scores = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
info = {}


def vf1(y, ids, probs):
    vi = np.array(ids); p = np.array(probs).argmax(1)
    return f1_score(y[vi], p, average="macro", labels=np.unique(y[vi]))


def add(key, f):
    m = re.match(r"(?:(.*)_)?s(\d+)$", os.path.basename(f)[:-5])
    name, seed = (m.group(1) or "base"), int(m.group(2))
    d = json.load(open(f)); a = d["args"]
    own = tuple((k, a.get(k, 1.0 if k == "server_lr" else None)) for k in OWN.get(a["method"], []))
    base_cfg = (a["local_epochs"], a["lr"], a.get("dp_clip") if a.get("dp_clip_only") or a.get("dp_eps") else None, own)
    y = np.array(d["labels_all"])
    variants = {"main": None}
    for ck in d["ckpts"]:
        for v in (ck.get("ft_var") or {}):
            variants[v] = v
    for vname in variants:
        if vname == "main":
            cfg = base_cfg; extra = {k: v for k, v in own}
        else:  # a fine-tuning variant "E:lr:mode" replaces the run's own fine-tuning settings
            E, lr_f, mode = vname.split(":")
            cfg = (base_cfg[0], base_cfg[1], base_cfg[2], (("ft_lr", float(lr_f)), ("ft_epochs", int(E)), ("ft_mode", mode)))
            extra = dict(ft_lr=float(lr_f), ft_epochs=int(E), ft_mode=mode, ft_var=vname)
        if vname == "main" and a["method"] in ("fedavg_ft", "central_ft"):
            extra = dict(extra, ft_mode="full")
            cfg = (cfg[0], cfg[1], cfg[2], cfg[3] + (("ft_mode", "full"),))
        info[(key, cfg)] = dict(lr=a["lr"], E=a["local_epochs"], extra=extra, name=name, model=a["model"], method=a["method"],
                                rounds=a["rounds"], dir=os.path.dirname(f).split("/res/")[-1])
        for ck in d["ckpts"]:
            if vname == "main":
                if ck["val_ids"]:
                    scores[key][cfg][seed][ck["round"]] = vf1(y, ck["val_ids"], ck["val_probs"])
            elif vname in (ck.get("ft_var") or {}) and ck["val_ids"]:
                scores[key][cfg][seed][ck["round"]] = vf1(y, ck["val_ids"], ck["ft_var"][vname]["val_probs"])


def files(root, pat):
    return sorted(glob.glob(f"{root}/{pat}"))


for m in ("fedavg", "local"):
    for f in files(R4, f"v4/dp/{m}/*.json") + files(R5, f"v5/dp/{m}/*.json"):
        add(f"dp/{m}/{os.path.basename(f).split('_')[0]}", f)
    for f in files(R3, f"v3/dp/{m}/clip_*.json"):
        add(f"dp/{m}/C1", f)
    for f in files(R5, f"v5/dpc10/{m}/*.json"):
        add(f"dpc10/{m}", f)
for sub, key in (("v4/ft/S1", "ft/S1"), ("v4/fedavgm/S1", "fedavgm/S1"), ("v4/gn/S1/local", "gn/S1/local"),
                 ("v4/gn/central", "gn/central"), ("v4/e5r80/S1/fedavg", "e5r80/S1/fedavg")):
    for f in files(R4, f"{sub}/*.json"):
        add(key, f)
for sub, key in (("v5/ftgrid/S1", "ft/S1"), ("v5/fedavgm/S1", "fedavgm/S1"), ("v5/centralft", "centralft")):
    for f in files(R5, f"{sub}/*.json"):
        add(key, f)

sel, rows = {}, []
for key, cfgs in sorted(scores.items()):
    best = None; nseeds = max(len(v) for v in cfgs.values())
    for cfg, seeds in cfgs.items():
        common = set.intersection(*[set(v) for v in seeds.values()])
        for rd in sorted(common):
            vals = [seeds[s][rd] for s in seeds]; mean = float(np.mean(vals))
            rows.append([key, info[(key, cfg)]["name"], str(info[(key, cfg)]["extra"]).replace(",", ";"), rd, len(vals), round(mean, 5)])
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
    fh.write("key,config,extra,round,n_seeds,mean_val_macroF1\n")
    fh.writelines(",".join(map(str, r)) + "\n" for r in rows)
for k, v in sel.items():
    print(f"{k:18s} {v['dir']:20s} {v['name']:22s} {str(v['extra']):60s} round={v['round']:3d} valF1={v['val_f1']:.4f} n={v['n_seeds']}")
