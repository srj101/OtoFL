"""Analysis of the v2 runs (PROTOCOL_v2.md section 8). Reads the selected configurations and writes
ana_v2/*.json with every number the revised paper reports.

Usage: python analyze_v2.py RESULTS_DIR SELECTED_JSON CACHE_INDEX_JSON OUTDIR
"""
import sys, os, json, glob, math
from collections import defaultdict
import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, matthews_corrcoef, balanced_accuracy_score, roc_auc_score, confusion_matrix

R, SEL, IDX, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
sel = json.load(open(SEL))
idx = json.load(open(IDX))
CLS = idx["classes"]
GRP = np.array([f'{r["source"]}:{r["g_0.95"]}' for r in idx["records"]])
SEEDS = [100, 101, 102, 103, 104]
B_CONF, B_EXPL = 10000, 2000
rng0 = np.random.default_rng(2026)


def path(key, cfg, seed):
    if key.startswith("dp/"):
        m = key.split("/")[1]
        return f"{R}/v2/dp/{m}/{cfg}_s{seed}.json"
    return f"{R}/v2/{key}/{cfg}_s{seed}.json"


_cache = {}
def run(p):
    if p not in _cache:
        _cache[p] = json.load(open(p)) if os.path.exists(p) else None
    return _cache[p]


def ckpt(d, rnd):
    return next(c for c in d["ckpts"] if c["round"] == rnd)


def selected_runs(key, rnd=None, cfg=None, root=None):
    """{seed: (run, checkpoint)} for the selected configuration of `key`."""
    s = sel[key]; cfg = cfg or s["name"]; rnd = rnd or s["round"]
    out = {}
    for seed in SEEDS:
        p = path(key, cfg, seed) if root is None else f"{R}/{root}_s{seed}.json"
        d = run(p)
        if d is not None:
            out[seed] = (d, ckpt(d, rnd if root is None else max(c["round"] for c in d["ckpts"]) if rnd is None else rnd))
    return out


def present(y):
    return sorted(set(np.asarray(y).tolist()))


def mf1(y, p):
    return f1_score(y, p, average="macro", labels=present(y)) if len(y) else np.nan


def perclass(y, p, c):
    tp = int(((y == c) & (p == c)).sum()); fn = int(((y == c) & (p != c)).sum())
    fp = int(((y != c) & (p == c)).sum()); tn = int(((y != c) & (p != c)).sum())
    return dict(tp=tp, fn=fn, fp=fp, tn=tn)


def summarise_counts(cnts):
    tp, fn, fp, tn = (sum(c[k] for c in cnts) for k in ("tp", "fn", "fp", "tn"))
    f = lambda a, b: (a / (a + b)) if (a + b) else None
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, sens=f(tp, fn), spec=f(tn, fp), ppv=f(tp, fp), npv=f(tn, fn))


def seed_metrics(y, p, site):
    m = dict(acc=float((y == p).mean()), bacc=float(balanced_accuracy_score(y, p)), f1=float(mf1(y, p)),
             mcc=float(matthews_corrcoef(y, p)))
    for s in sorted(set(site.tolist())):
        k = site == s
        m[f"f1_site{s}"] = float(mf1(y[k], p[k])); m[f"bacc_site{s}"] = float(balanced_accuracy_score(y[k], p[k]))
        m[f"acc_site{s}"] = float((y[k] == p[k]).mean()); m[f"mcc_site{s}"] = float(matthews_corrcoef(y[k], p[k])) if len(set(y[k])) > 1 else np.nan
        m[f"n_site{s}"] = int(k.sum())
    sk = [k for k in m if k.startswith("f1_site")]
    m["f1_sitebal"] = float(np.mean([m[k] for k in sk]))
    m["bacc_sitebal"] = float(np.mean([m[k.replace("f1", "bacc")] for k in sk]))
    return m


def test_arrays(d, c):
    ids = np.array(c["test_ids"]); y = np.array(d["labels_all"])[ids]; p = np.array(c["test_probs"]).argmax(1)
    site = np.array(d["sites_all"])[ids]
    return ids, y, p, site


def describe(key, rnd=None, cfg=None):
    rs = selected_runs(key, rnd, cfg)
    per = {}
    cls_counts = defaultdict(lambda: defaultdict(list))
    for seed, (d, c) in rs.items():
        ids, y, p, site = test_arrays(d, c)
        per[seed] = seed_metrics(y, p, site)
        # worst client and client-balanced accuracy
        accs, off = [], 0
        for n in d["client_ntest"]:
            if n:
                accs.append(float((y[off:off + n] == p[off:off + n]).mean()))
            off += n
        per[seed]["worst"] = min(accs); per[seed]["client_bal_acc"] = float(np.mean(accs))
        if "site_probs" in c:  # common site-level test set
            f1s = []
            for k, sp in enumerate(c["site_probs"]):
                st = np.array(d["site_test_ids"][str(d["client_site"][k])])
                yt = np.array(d["labels_all"])[st]
                f1s.append(mf1(yt, np.array(sp).argmax(1)))
            per[seed]["commontest_f1_clientbal"] = float(np.mean(f1s)); per[seed]["commontest_f1_worst"] = float(np.min(f1s))
        for s in sorted(set(site.tolist())):
            for ci in present(y[site == s]):
                cls_counts[s][ci].append(perclass(y[site == s], p[site == s], ci))
    agg = {k: [float(np.nanmean([per[s][k] for s in per])), float(np.nanstd([per[s][k] for s in per], ddof=1)) if len(per) > 1 else 0.0]
           for k in per[next(iter(per))]} if per else {}
    pc = {f"site{s}": {CLS[ci]: summarise_counts(v) for ci, v in d2.items()} for s, d2 in cls_counts.items()}
    return dict(key=key, n_seeds=len(per), per_seed=per, mean_sd=agg, perclass=pc)


def boot_diff(A, B, metric="f1", site_only=None, nboot=B_EXPL, rng=None):
    """Two-level bootstrap of the mean per-seed metric difference A - B (seeds, then groups within site)."""
    rng = rng or rng0
    seeds = sorted(set(A) & set(B))
    data = []
    for s in seeds:
        dA, cA = A[s]; dB, cB = B[s]
        iA, yA, pA, sA = test_arrays(dA, cA); iB, yB, pB, sB = test_arrays(dB, cB)
        oB = {i: j for j, i in enumerate(iB)}
        perm = np.array([oB[i] for i in iA]); pB, yB = pB[perm], yB[perm]
        assert (yA == yB).all()
        keep = np.ones(len(iA), bool) if site_only is None else (sA == site_only)
        g = GRP[iA[keep]]; data.append((yA[keep], pA[keep], pB[keep], sA[keep], g))
    def stat(y, a, b):
        return (mf1(y, a) - mf1(y, b)) if metric == "f1" else (balanced_accuracy_score(y, a) - balanced_accuracy_score(y, b))
    obs_seed = np.array([stat(y, a, b) for y, a, b, _, _ in data])
    pre = []
    for y, a, b, st, g in data:  # group index lists per site
        per_site = []
        for s in sorted(set(st.tolist())):
            gs = np.unique(g[st == s]); members = [np.where((g == gg))[0] for gg in gs]
            per_site.append(members)
        pre.append(per_site)
    bs = np.empty(nboot)
    for t in range(nboot):
        vals = []
        for j in rng.integers(0, len(data), len(data)):
            y, a, b, _, _ = data[j]
            ix = np.concatenate([np.concatenate([m[k] for k in rng.integers(0, len(m), len(m))]) for m in pre[j]])
            vals.append(stat(y[ix], a[ix], b[ix]))
        bs[t] = np.mean(vals)
    est = float(obs_seed.mean())
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1.0 / nboot))
    tci = stats.t.interval(0.95, len(obs_seed) - 1, loc=est, scale=stats.sem(obs_seed)) if len(obs_seed) > 1 else (np.nan, np.nan)
    return dict(diff=est, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p=p, n_seeds=len(seeds),
                seed_diffs=obs_seed.tolist(), t_ci=[float(tci[0]), float(tci[1])], nboot=nboot,
                wins=int((obs_seed > 0).sum()))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run_max = 0
    for r, i in enumerate(order):
        run_max = max(run_max, (m - r) * ps[i]); adj[i] = min(1.0, run_max)
    return adj.tolist()


def extra_eval(key, rnd=None):
    """Untouched Turkish cohort and KPJ, for two-site models."""
    rs = selected_runs(key, rnd)
    out = defaultdict(list)
    for seed, (d, c) in rs.items():
        e = c.get("extra") or {}
        yall = np.array(d["labels_all"])
        if "untouched" in e:
            ids = np.array(e["untouched_ids"]); y = yall[ids]; p = np.array(e["untouched"]).argmax(1)
            m = dict(f1=mf1(y, p), bacc=balanced_accuracy_score(y, p), acc=float((y == p).mean()), n=len(y))
            for ci in present(y):
                m[f"sens_{CLS[ci]}"] = perclass(y, p, ci)
            m["aom_counts"] = perclass(y, p, 2)
            out["untouched"].append(m)
        for v in [k for k in e if k.startswith("kpj_") and k != "kpj_test_ids"]:
            ids = np.array(e["kpj_test_ids"]); y = yall[ids]; p = np.array(e[v]).argmax(1)
            m = dict(f1=mf1(y, p), bacc=balanced_accuracy_score(y, p), acc=float((y == p).mean()), n=len(y),
                     counts={CLS[ci]: perclass(y, p, ci) for ci in present(y)})
            out[v].append(m)
    res = {}
    for k, L in out.items():
        res[k] = dict(f1=[float(np.mean([m["f1"] for m in L])), float(np.std([m["f1"] for m in L], ddof=1)) if len(L) > 1 else 0],
                      bacc=[float(np.mean([m["bacc"] for m in L])), float(np.std([m["bacc"] for m in L], ddof=1)) if len(L) > 1 else 0],
                      n=L[0]["n"], n_seeds=len(L))
        if k == "untouched":
            res[k]["aom"] = summarise_counts([m["aom_counts"] for m in L])
            res[k]["perclass"] = {c: summarise_counts([m[f"sens_{c}"] for m in L if f"sens_{c}" in m]) for c in CLS if any(f"sens_{c}" in m for m in L)}
        else:
            res[k]["perclass"] = {c: summarise_counts([m["counts"][c] for m in L if c in m["counts"]]) for c in CLS if any(c in m["counts"] for m in L)}
    return res


def threshold_aom(key, rnd=None):
    """AOM-vs-rest threshold at Site 2 chosen on validation (Youden), applied once to test."""
    rs = selected_runs(key, rnd)
    cnt_def, cnt_thr, thr_list = [], [], []
    for seed, (d, c) in rs.items():
        yall = np.array(d["labels_all"]); sall = np.array(d["sites_all"])
        vi = np.array(c["val_ids"]); vp = np.array(c["val_probs"])
        k = sall[vi] == 1
        yv = (yall[vi][k] == 2).astype(int); sv = vp[k][:, 2]
        if yv.sum() == 0 or yv.sum() == len(yv):
            continue
        cand = np.unique(sv); best = max(cand, key=lambda t: ((sv >= t) & (yv == 1)).sum() / yv.sum() + ((sv < t) & (yv == 0)).sum() / (len(yv) - yv.sum()))
        thr_list.append(float(best))
        ti = np.array(c["test_ids"]); tp = np.array(c["test_probs"]); kt = sall[ti] == 1
        yt = (yall[ti][kt] == 2); st = tp[kt][:, 2]
        cnt_def.append(perclass(yt.astype(int), (tp[kt].argmax(1) == 2).astype(int), 1))
        cnt_thr.append(perclass(yt.astype(int), (st >= best).astype(int), 1))
    return dict(default=summarise_counts(cnt_def), validated=summarise_counts(cnt_thr), thresholds=thr_list, n_seeds=len(thr_list))


def resources(key, rnd=None):
    rs = selected_runs(key, rnd)
    L = []
    for seed, (d, c) in rs.items():
        r = d["resources"]; K = len(d["client_site"])
        frac = c["round"] / d["args"]["rounds"]
        L.append(dict(exposures=c["exposures"], steps=c["steps"], MB_up_total=r["bytes_up"] * frac / 2**20, MB_down_total=r["bytes_down"] * frac / 2**20,
                      MB_per_client=(r["bytes_up"] + r["bytes_down"]) * frac / 2**20 / max(K, 1), shared=r["shared_params"], local=r["local_params"],
                      trainable=r["trainable_params"], time_s=d["time_s"], E=d["args"]["local_epochs"], rounds=c["round"], K=K))
    return {k: float(np.mean([l[k] for l in L])) for k in L[0]} if L else {}


if __name__ == "__main__":
    A = {}
    keys = sorted(sel)
    for k in keys:
        if k.startswith("dp/"):
            continue
        A.setdefault("describe", {})[k] = describe(k)
        A.setdefault("resources", {})[k] = resources(k)
    for k in keys:
        if "/S1/" in k or k.endswith("/central"):
            A.setdefault("extra", {})[k] = extra_eval(k)
            if "/S1/" in k or k.endswith("central"):
                A.setdefault("threshold", {})[k] = threshold_aom(k)
    # confirmatory comparisons
    conf = []
    for sc in ("S1", "S2", "S3"):
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local")):
            ka, kb = f"fenet5/{sc}/{a}", f"fenet5/{sc}/{b}"
            if ka in sel and kb in sel:
                conf.append((f"{sc}: {a} - {b}", boot_diff(selected_runs(ka), selected_runs(kb), nboot=B_CONF)))
    ps = [c[1]["p"] for c in conf]
    for (n, c), ph in zip(conf, holm(ps) if ps else []):
        c["p_holm"] = ph
    A["confirmatory"] = dict(conf)
    json.dump(A, open(f"{OUT}/ana_v2.json", "w"), indent=1, default=float)
    print("written", f"{OUT}/ana_v2.json")
