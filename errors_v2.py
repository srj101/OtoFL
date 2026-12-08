"""Error analyses of the v2 primary scenario, computed from the saved predictions (no retraining).

  (a) COM recall on the unseen hospital (KPJ) split by the source sub-label
      (chronic active vs chronic inactive otitis media without cholesteatoma);
  (b) where missed AOM images go (development Site 2 test sets and the untouched cohort),
      and the model's confidence on missed versus detected AOM.
Writes OUT_DIR/errors_v2.json and PAPER_DIR/tables/v2_errors_rows.tex.

Usage: python errors_v2.py RES_S1 SELECTED_JSON CACHE_INDEX OUT_DIR PAPER_DIR
"""
import json, os, sys
from collections import Counter, defaultdict
import numpy as np

R1, SEL, IDX, OUT, PAPER = sys.argv[1:6]
sel = json.load(open(SEL)); idx = json.load(open(IDX)); REC = idx["records"]
CLS = idx["classes"]; AOM, COM = CLS.index("AOM"), CLS.index("COM")
SEEDS = [100, 101, 102, 103, 104]
SRC = np.array([r["source"] for r in REC]); SUB = np.array([r["src_label"] for r in REC])
LAB = np.array([r["label"] for r in REC])
METHODS = ["central", "local", "fedavg", "fedbn", "fedper"]


def runs(m):
    key = "fenet5/central" if m == "central" else f"fenet5/S1/{m}"
    s = sel[key]; out = []
    for seed in SEEDS:
        p = f"{R1}/v2/{key}/{s['name']}_s{seed}.json"
        if os.path.exists(p):
            d = json.load(open(p)); out.append((d, next(c for c in d["ckpts"] if c["round"] == s["round"])))
    return out


res = {"kpj_com_subtype": {}, "aom_site2": {}, "aom_untouched": {}}
for m in METHODS:
    R = runs(m)
    # (a) KPJ COM recall by sub-label
    kp = {}
    for f in ("kpj_site0", "kpj_site1", "kpj_adabn", "kpj_ft"):
        tally = defaultdict(Counter)
        for d, c in R:
            e = c["extra"]
            if f not in e:
                continue
            ids = np.array(e["kpj_test_ids"]); p = np.array(e[f]).argmax(1)
            for i, pi in zip(ids, p):
                if LAB[i] == COM:
                    tally[SUB[i]][CLS[pi]] += 1
        if tally:
            kp[f] = {sub: dict(n=sum(t.values()), recall=t["COM"] / sum(t.values()), pred=dict(t)) for sub, t in tally.items()}
    res["kpj_com_subtype"][m] = kp

    # (b) AOM errors on the development Site 2 test sets and the untouched cohort
    for tag, getter in (("aom_site2", lambda d, c: (np.array(c["test_ids"]), np.array(c["test_probs"]))),
                        ("aom_untouched", lambda d, c: (np.array(c["extra"]["untouched_ids"]), np.array(c["extra"]["untouched"])))):
        pred, conf_hit, conf_miss, pa_hit, pa_miss = Counter(), [], [], [], []
        for d, c in R:
            try:
                ids, pr = getter(d, c)
            except KeyError:
                continue
            k = LAB[ids] == AOM
            for i, q in zip(ids[k], pr[k]):
                pi = int(q.argmax()); pred[CLS[pi]] += 1
                hit = pi == AOM
                (conf_hit if hit else conf_miss).append(float(q.max()))
                (pa_hit if hit else pa_miss).append(float(q[AOM]))
        n = sum(pred.values())
        if not n:
            continue
        res[tag][m] = dict(
            n=n, sens=pred["AOM"] / n, pred=dict(pred),
            conf_hit=float(np.median(conf_hit)) if conf_hit else None,
            conf_miss=float(np.median(conf_miss)) if conf_miss else None,
            paom_miss_median=float(np.median(pa_miss)) if pa_miss else None)

os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/errors_v2.json", "w"), indent=1)

NAMES = dict(central="Centralised", local="Local", fedavg="FedAvg", fedbn="FedBN", fedper="FedPer")
ACT, INA = "chronic active otitis media without cholesteatoma", "chronic inactive otitis media"
pc = lambda x: f"{100 * x:.0f}"
rows = []
for m in METHODS:
    cells = []
    for tag in ("aom_site2", "aom_untouched"):
        v = res[tag][m]; miss = v["n"] - v["pred"].get("AOM", 0)
        cells += [pc(v["sens"]), f'{v["pred"].get("Normal", 0)}/{miss}', f'{v["pred"].get("COM", 0)}/{miss}']
    kp = res["kpj_com_subtype"][m]
    for f in ("kpj_site0", "kpj_ft"):
        cells += [pc(kp[f][ACT]["recall"]), pc(kp[f][INA]["recall"])]
    rows.append(NAMES[m] + " & " + " & ".join(cells) + r" \\")
os.makedirs(f"{PAPER}/tables", exist_ok=True)
open(f"{PAPER}/tables/v2_errors_rows.tex", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
