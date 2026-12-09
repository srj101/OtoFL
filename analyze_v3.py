"""Stage-3 analysis (PROTOCOL_v3_addendum.md). Writes OUT/ana_v3.json.

Primary inference: corrected repeated k-fold t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004) over
25 split-runs per cell (5 repeats x 5 grouped folds; fold 0 = the v2 runs), Holm over the 11 v2
confirmatory comparisons. Every model is scored at the configuration and checkpoint chosen on
validation data (selected_v2.json for v2 cells, selected_v3.json for the stage-3 additions).

Usage: python analyze_v3.py STAGE1_RES STAGE3_RES SELECTED_V2 SELECTED_V3 CACHE_INDEX OUTDIR
"""
import sys, os, json, math
from collections import defaultdict
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

R1, R3, SEL2, SEL3, IDX, OUT = sys.argv[1:7]
os.makedirs(OUT, exist_ok=True)
sel2 = json.load(open(SEL2)); sel3 = json.load(open(SEL3)) if os.path.exists(SEL3) else {}
idx = json.load(open(IDX)); CLS = idx["classes"]; NC = len(CLS)
SEEDS = [100, 101, 102, 103, 104]; FOLDS = range(5)
R_TT = 0.25  # n_test / n_train for 5-fold CV
AOM = CLS.index("AOM")


# ------------------------------------------------------------------ metrics
def cmat(y, p):
    return np.bincount(np.asarray(y) * NC + np.asarray(p), minlength=NC * NC).reshape(NC, NC)


def f1_cm(C):
    tp = np.diag(C).astype(float); fp = C.sum(0) - tp; fn = C.sum(1) - tp; pres = C.sum(1) > 0
    f = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    return float(f[pres].mean()) if pres.any() else np.nan


def mf1(y, p):
    return f1_cm(cmat(y, p))


def bacc(y, p):
    C = cmat(y, p); pres = C.sum(1) > 0
    return float((np.diag(C)[pres] / C.sum(1)[pres]).mean())


def ece(y, P, bins=15):
    conf = P.max(1); pred = P.argmax(1); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        k = (conf > lo) & (conf <= lo + 1 / bins)
        if k.any():
            e += k.mean() * abs((pred[k] == y[k]).mean() - conf[k].mean())
    return float(e)


def brier(y, P):
    Y = np.eye(NC)[y]
    return float(((P - Y) ** 2).sum(1).mean())


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def msd(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)] if v else [None, None, 0]


# ------------------------------------------------------------------ loading
_c = {}
def load(p):
    if p not in _c:
        _c[p] = json.load(open(p)) if os.path.exists(p) else None
    return _c[p]


def ck(d, rnd):
    return next(c for c in d["ckpts"] if c["round"] == rnd)


def cell(scen, method):
    """{(seed, fold): (run, checkpoint)} for all available split-runs of a cell."""
    out = {}
    if method in ("silobn", "fedavg_gn", "fedrs") or scen in ("shared", "dino"):
        s = sel3.get(f"{scen}/{method}")
        if s is None:
            return out
        rnd = s["round"]
        for seed in SEEDS:
            d = load(f"{R3}/v3/grid/{scen}/{method}/{s['name']}_s{seed}.json")
            if d is not None:
                out[(seed, 0)] = (d, ck(d, rnd))
        if scen != "dino":
            for seed in SEEDS:
                for f in range(1, 5):
                    d = load(f"{R3}/v3/cv/{scen}/{method}/s{seed}_f{f}.json")
                    if d is not None:
                        out[(seed, f)] = (d, ck(d, rnd))
        return out
    if method == "fedavg_adabn":
        rnd = sel2[f"fenet5/{scen}/fedavg"]["round"]
        for seed in SEEDS:
            for f in FOLDS:
                d = load(f"{R3}/v3/cv/{scen}/fedavg_adabn/s{seed}_f{f}.json")
                if d is not None:
                    out[(seed, f)] = (d, ck(d, rnd))
        return out
    s = sel2[f"fenet5/{scen}/{method}"]; rnd = s["round"]
    for seed in SEEDS:
        d = load(f"{R1}/v2/fenet5/{scen}/{method}/{s['name']}_s{seed}.json")
        if d is not None:
            out[(seed, 0)] = (d, ck(d, rnd))
        for f in range(1, 5):
            d = load(f"{R3}/v3/cv/{scen}/{method}/s{seed}_f{f}.json")
            if d is not None:
                out[(seed, f)] = (d, ck(d, rnd))
    return out


def arrays(d, c):
    ids = np.array(c["test_ids"]); y = np.array(d["labels_all"])[ids]
    P = np.array(c["test_probs"]); site = np.array(d["sites_all"])[ids]
    return ids, y, P, site


def run_metrics(d, c):
    ids, y, P, site = arrays(d, c); p = P.argmax(1)
    m = dict(f1=mf1(y, p), bacc=bacc(y, p), ece=ece(y, P), brier=brier(y, P))
    fs = []
    for s in sorted(set(site.tolist())):
        k = site == s; m[f"f1_site{s}"] = mf1(y[k], p[k]); fs.append(m[f"f1_site{s}"])
    m["f1_sitebal"] = float(np.mean(fs))
    K = len(d["client_site"])
    if K > len(set(d["client_site"])) and d["client_site"][0] != -1:
        own, off = [], 0
        for n in d["client_ntest"]:
            if n:
                own.append(mf1(y[off:off + n], p[off:off + n]))
            off += n
        m["client_bal_f1_own"] = float(np.mean(own))
        if "site_probs" in c:
            m["client_bal_f1_common"] = float(np.mean([mf1(np.array(d["labels_all"])[np.array(d["site_test_ids"][str(d["client_site"][k])])],
                                                           np.array(sp).argmax(1)) for k, sp in enumerate(c["site_probs"])]))
    e = c.get("extra") or {}
    if "untouched" in e:
        yu = np.array(d["labels_all"])[np.array(e["untouched_ids"])]; m["f1_untouched"] = mf1(yu, np.array(e["untouched"]).argmax(1))
    # per-class AUROC (one-vs-rest) on the pooled test set, classes present with >= 2 positives
    for i in range(NC):
        yi = (y == i).astype(int)
        if 2 <= yi.sum() < len(yi):
            m[f"auc_{CLS[i]}"] = float(roc_auc_score(yi, P[:, i]))
    return m


def summarise(rs):
    per = {k: run_metrics(d, c) for k, (d, c) in rs.items()}
    keys = sorted(set().union(*[set(v) for v in per.values()])) if per else []
    return dict(n=len(per), mean_sd={k: msd([per[r].get(k) for r in per]) for k in keys}), per


# ------------------------------------------------------------------ corrected repeated-CV t-test
def corrected_t(diffs, r=R_TT):
    d = np.asarray(diffs, float); J = len(d)
    if J < 3:
        return None
    m = d.mean(); v = d.var(ddof=1); se = math.sqrt((1 / J + r) * v) if v > 0 else 1e-12
    t = m / se; df = J - 1; p = float(2 * stats.t.sf(abs(t), df)); h = stats.t.ppf(0.975, df) * se
    mde = (stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)) * se
    naive_p = float(stats.ttest_1samp(d, 0).pvalue)
    return dict(diff=float(m), ci=[float(m - h), float(m + h)], t=float(t), df=df, p=p, n_splits=J, a_better=int((d > 0).sum()),
                mde80=float(mde), sd=float(math.sqrt(v)), p_uncorrected=naive_p)


def compare(A, B, metric="f1"):
    keys = sorted(set(A) & set(B))
    if len(keys) < 3:
        return None
    MA = {k: run_metrics(*A[k]) for k in keys}; MB = {k: run_metrics(*B[k]) for k in keys}
    keys = [k for k in keys if MA[k].get(metric) is not None and MB[k].get(metric) is not None]
    diffs = [MA[k][metric] - MB[k][metric] for k in keys]
    res = corrected_t(diffs)
    if res:
        res["metric"] = metric
        res["repeat_means"] = [float(np.mean([dd for k, dd in zip(keys, diffs) if k[0] == s])) for s in SEEDS if any(k[0] == s for k in keys)]
        res["fold0_only"] = corrected_t([dd for k, dd in zip(keys, diffs) if k[1] == 0])
    return res


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); rm = 0
    for r, i in enumerate(order):
        rm = max(rm, (m - r) * ps[i]); adj[i] = min(1.0, rm)
    return adj.tolist()


def family(items):
    ok = [(n, c) for n, c in items if c]
    for (n, c), ph in zip(ok, holm([c["p"] for _, c in ok])):
        c["p_holm"] = ph; c["family_size"] = len(ok)
    return dict(ok)


# ------------------------------------------------------------------ per-class with honest denominators
def perclass_site(rs, site_id):
    """Per class at one site: for each repeat (seed) the 5 folds test every image once; report the mean
    over repeats of sensitivity/PPV with a Wilson CI on the number of unique images."""
    out = {}
    by_seed = defaultdict(list)
    for (seed, f), (d, c) in rs.items():
        by_seed[seed].append((d, c))
    for i in range(NC):
        sens, ppv, nuniq = [], [], set()
        for seed, L in by_seed.items():
            tp = fn = fp = 0
            for d, c in L:
                ids, y, P, site = arrays(d, c); p = P.argmax(1); k = site == site_id
                tp += int(((y == i) & (p == i) & k).sum()); fn += int(((y == i) & (p != i) & k).sum()); fp += int(((y != i) & (p == i) & k).sum())
                nuniq |= set(ids[(y == i) & k].tolist())
            if tp + fn:
                sens.append(tp / (tp + fn))
            if tp + fp:
                ppv.append(tp / (tp + fp))
        if sens:
            n = len(nuniq); s = float(np.mean(sens))
            out[CLS[i]] = dict(sens=s, sens_range=[min(sens), max(sens)], sens_wilson=wilson(round(s * n), n), n_unique=n,
                               ppv=float(np.mean(ppv)) if ppv else None, n_repeats=len(sens))
    return out


def untouched_perclass(rs):
    out = {}
    for i in range(NC):
        L = []
        for (seed, f), (d, c) in rs.items():
            e = c.get("extra") or {}
            if "untouched" not in e:
                continue
            y = np.array(d["labels_all"])[np.array(e["untouched_ids"])]; p = np.array(e["untouched"]).argmax(1)
            if (y == i).any():
                L.append((((y == i) & (p == i)).sum() / (y == i).sum(), int((y == i).sum()),
                          ((y == i) & (p == i)).sum() / max((p == i).sum(), 1)))
        if L:
            s = float(np.mean([a for a, _, _ in L])); n = L[0][1]
            out[CLS[i]] = dict(sens=s, sens_wilson=wilson(round(s * n), n), n=n, ppv=float(np.mean([b for _, _, b in L])), n_runs=len(L))
    return out



# ------------------------------------------------------------------ fold-0 / secondary helpers
def runs_at(path_tpl, rnd):
    out = {}
    for seed in SEEDS:
        d = load(path_tpl.format(seed=seed))
        if d is not None:
            try:
                out[(seed, 0)] = (d, ck(d, rnd))
            except StopIteration:
                pass
    return out


def v2_fold0(key, sub):
    s = sel2.get(key)
    return runs_at(f"{R1}/v2/{sub}/{s['name']}_s{{seed}}.json", s["round"]) if s else {}


def v3_sel(key, sub):
    s = sel3.get(key)
    if not s:
        return {}, None
    stem = "" if s["name"] == "base" else f"{s['name']}_"  # unprefixed runs (e.g. long/*/s100.json) are selected as "base"
    return runs_at(f"{R3}/v3/{sub}/{stem}s{{seed}}.json", s["round"]), s


def paired_seed(A_, B_, metric="f1"):
    """Exploratory fold-0 comparison: plain paired t over the five seeds (no CV correction needed, one split per seed)."""
    ks = sorted(set(A_) & set(B_))
    if len(ks) < 2:
        return None
    a = np.array([run_metrics(*A_[k]).get(metric, np.nan) for k in ks]); b = np.array([run_metrics(*B_[k]).get(metric, np.nan) for k in ks])
    d = a - b; d = d[~np.isnan(d)]
    if len(d) < 2:
        return None
    se = d.std(ddof=1) / math.sqrt(len(d)); tq = stats.t.ppf(0.975, len(d) - 1)
    p = float(2 * stats.t.sf(abs(d.mean() / se), len(d) - 1)) if se > 0 else float(d.mean() == 0)
    return dict(diff=float(d.mean()), ci=[float(d.mean() - tq * se), float(d.mean() + tq * se)], p=p, n=len(d), a_better=int((d > 0).sum()),
                a=msd(a.tolist()), b=msd(b.tolist()))


def aom_site1(rs):
    tp = n = 0
    for d, c in rs.values():
        ids, y, P, site = arrays(d, c); k = (site == 1) & (y == AOM)
        tp += int((P[k].argmax(1) == AOM).sum()); n += int(k.sum())
    return dict(tp=tp, n=n, sens=tp / n if n else None)


def dp_cell(rs):
    if not rs:
        return None
    S, _ = summarise(rs)
    eps = [d["eps_spent"] for d, _ in rs.values() if d.get("eps_spent")]
    sig = [d["sigma"] for d, _ in rs.values() if d.get("sigma") is not None]
    return dict(n=S["n"], f1=S["mean_sd"].get("f1"), f1_site0=S["mean_sd"].get("f1_site0"), f1_site1=S["mean_sd"].get("f1_site1"),
                aom_site1=aom_site1(rs), eps_spent_per_client=np.mean(eps, 0).tolist() if eps else None,
                sigma_per_client=np.mean(sig, 0).tolist() if sig else None)


def cross_cell(method):
    """S1 cross-site recognition: client k's model scored on the other site's test images (fold 0, v2 config)."""
    s = sel2.get(f"fenet5/S1/{method}")
    if not s:
        return None
    L = {0: [], 1: []}; aom = dict(tp=0, n=0)
    for seed in SEEDS:
        d = load(f"{R3}/v3/cross/S1/{method}/s{seed}.json")
        if d is None:
            continue
        e = ck(d, s["round"]).get("extra") or {}
        for k in (0, 1):
            if f"cross_site{k}" not in e:
                continue
            ids = np.array(e[f"cross_site{k}_ids"]); y = np.array(d["labels_all"])[ids]; p = np.array(e[f"cross_site{k}"]).argmax(1)
            L[k].append(mf1(y, p))
            if k == 0:  # Chilean model on Turkish test images
                m = y == AOM; aom["tp"] += int((p[m] == AOM).sum()); aom["n"] += int(m.sum())
    return dict(chile_model_on_turkey_f1=msd(L[0]), turkey_model_on_chile_f1=msd(L[1]), chile_model_turkish_aom=aom, n_seeds=len(L[0]))


def siteid3(name):
    L = []
    for seed in SEEDS:
        d = load(f"{R3}/v3/siteid/{name}_s{seed}.json")
        if d is None:
            continue
        c = d["ckpts"][-1]; ids = np.array(c["test_ids"]); y = np.array(d["labels_all"])[ids]; pr = np.array(c["test_probs"])
        L.append(dict(auc=float(roc_auc_score(y, pr[:, 1])), bacc=float(bacc(y, pr.argmax(1)))))
    return dict(auc=msd([l["auc"] for l in L]), bacc=msd([l["bacc"] for l in L]), n_seeds=len(L))

# ------------------------------------------------------------------ main
if __name__ == "__main__":
    A = dict(cells={}, confirmatory={}, confirmatory_sitebal={}, confirmatory_S2_common={}, controls={}, shared={}, exploratory={},
             perclass={}, untouched_perclass={}, dp={}, long={}, edge={}, fold0={}, cross={}, siteid={})
    CELLS = {}
    for s in ("S1", "S2", "S3"):
        for m in ("local", "fedavg", "fedbn", "fedper", "fedrep", "fedavg_adabn", "silobn", "fedavg_gn"):
            CELLS[(s, m)] = cell(s, m)
    for m in ("local", "fedavg", "fedbn", "fedper"):
        CELLS[("shared", m)] = cell("shared", m)
    for (s, m), rs in CELLS.items():
        if rs:
            A["cells"][f"{s}/{m}"], _ = summarise(rs)
    # confirmatory family: same 11 comparisons as v2
    conf, conf_sb, conf_common = [], [], []
    for sc in ("S1", "S2", "S3"):
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local")):
            conf.append((f"{sc}: {a} - {b}", compare(CELLS[(sc, a)], CELLS[(sc, b)])))
            conf_sb.append((f"{sc}: {a} - {b}", compare(CELLS[(sc, a)], CELLS[(sc, b)], "f1_sitebal")))
            if sc in ("S2", "S3"):
                conf_common.append((f"{sc}: {a} - {b}", compare(CELLS[(sc, a)], CELLS[(sc, b)], "client_bal_f1_common")))
    for a, b in (("fedper", "local"), ("fedbn", "fedavg")):
        conf.append((f"Untouched Site 2: {a} - {b}", compare(CELLS[("S1", a)], CELLS[("S1", b)], "f1_untouched")))
    A["confirmatory"] = family(conf)
    A["confirmatory_sitebal"] = family(conf_sb)
    A["confirmatory_S2_common"] = {n: c for n, c in conf_common if c}
    # normalisation controls (exploratory family, Holm within)
    ctr = []
    for sc in ("S1", "S2", "S3"):
        for c_ in ("silobn", "fedavg_gn", "fedavg_adabn"):
            ctr.append((f"{sc}: {c_} - fedavg", compare(CELLS[(sc, c_)], CELLS[(sc, "fedavg")])))
            ctr.append((f"{sc}: fedbn - {c_}", compare(CELLS[(sc, "fedbn")], CELLS[(sc, c_)])))
    A["controls"] = family(ctr)
    A["controls_sitebal"] = {n: compare(CELLS[(n.split(':')[0], n.split(': ')[1].split(' - ')[0])], CELLS[(n.split(':')[0], n.split(' - ')[1])], "f1_sitebal")
                             for n in A["controls"]}
    # shared-class analysis on 25 splits
    A["shared"] = family([(f"shared: {a} - {b}", compare(CELLS[("shared", a)], CELLS[("shared", b)]))
                          for a, b in (("fedbn", "fedavg"), ("fedper", "local"), ("fedper", "fedbn"), ("fedavg", "local"))])
    A["shared_sitebal"] = {f"shared: {a} - {b}": compare(CELLS[("shared", a)], CELLS[("shared", b)], "f1_sitebal")
                           for a, b in (("fedbn", "fedavg"), ("fedper", "local"))}
    # further exploratory 25-split comparisons
    ex = []
    for sc in ("S1", "S2", "S3"):
        ex.append((f"{sc}: fedavg - local", compare(CELLS[(sc, "fedavg")], CELLS[(sc, "local")])))
        ex.append((f"{sc}: fedbn - local", compare(CELLS[(sc, "fedbn")], CELLS[(sc, "local")])))
        if CELLS[(sc, "fedrep")]:
            ex.append((f"{sc}: fedrep - local", compare(CELLS[(sc, "fedrep")], CELLS[(sc, "local")])))
    for sc in ("S1",):
        for site in (0, 1):
            for a, b in (("fedbn", "fedavg"), ("fedper", "local"), ("fedrep", "local")):
                ex.append((f"{sc} site{site}: {a} - {b}", compare(CELLS[(sc, a)], CELLS[(sc, b)], f"f1_site{site}")))
    A["exploratory"] = {n: c for n, c in ex if c}
    # per-class with unique-image denominators
    for (s, m), rs in CELLS.items():
        if rs and s in ("S1", "shared"):
            A["perclass"][f"{s}/{m}"] = {f"site{k}": perclass_site(rs, k) for k in (0, 1)}
        if rs and s == "S1":
            A["untouched_perclass"][f"S1/{m}"] = untouched_perclass(rs)
    # ---- DP: v2 arms, per-client sigma, clip-only
    for m in ("fedavg", "local"):
        for e in ("eps0", "eps2", "eps4", "eps8"):
            A["dp"][f"v2 {m} {e}"] = dp_cell(v2_fold0(f"dp/{m}/{e}", f"dp/{m}"))
    for e in ("eps2", "eps4", "eps8"):
        rs, _ = v3_sel(f"dp/fedavg_own/{e}", "dp/fedavg_own"); A["dp"][f"fedavg_own {e}"] = dp_cell(rs)
        if rs:
            A["dp"][f"fedavg_own - fedavg {e}"] = paired_seed(rs, v2_fold0(f"dp/fedavg/{e}", "dp/fedavg"))
            A["dp"][f"fedavg_own - local {e}"] = paired_seed(rs, v2_fold0(f"dp/local/{e}", "dp/local"))
    for m in ("fedavg", "local"):
        rs, _ = v3_sel(f"dp/{m}/clip", f"dp/{m}"); A["dp"][f"{m} clip-only"] = dp_cell(rs)
        if rs:
            A["dp"][f"{m} clip-only - non-private"] = paired_seed(rs, v2_fold0(f"dp/{m}/eps0", f"dp/{m}"))
    # ---- long runs (80 rounds) and grid-edge reselection
    for sc in ("S1", "S2", "S3"):
        for m in ("fedavg", "fedbn", "fedprox"):
            rs, s3 = v3_sel(f"long/{sc}/{m}", f"long/{sc}/{m}")
            if rs:
                A["long"][f"{sc}/{m}"] = dict(round=s3["round"], cmp_vs_40=paired_seed(rs, v2_fold0(f"fenet5/{sc}/{m}", f"fenet5/{sc}/{m}")))
        for m in ("local", "fedavg", "fedbn", "fedper"):
            s3 = sel3.get(f"edge/{sc}/{m}"); s2 = sel2.get(f"fenet5/{sc}/{m}")
            if not s3:
                continue
            changed = (s3["name"], s3["round"]) != (s2["name"], s2["round"])
            sub = f"edge/{sc}/{m}" if not os.path.exists(f"{R1}/v2/fenet5/{sc}/{m}/{s3['name']}_s100.json") else f"fenet5/{sc}/{m}"
            base = R3 if sub.startswith("edge") else R1
            new = runs_at(f"{base}/{'v3' if base == R3 else 'v2'}/{sub}/{s3['name']}_s{{seed}}.json", s3["round"])
            A["edge"][f"{sc}/{m}"] = dict(v2=f"{s2['name']}@{s2['round']}", reselected=f"{s3['name']}@{s3['round']}", changed=changed,
                                         cmp=paired_seed(new, v2_fold0(f"fenet5/{sc}/{m}", f"fenet5/{sc}/{m}")) if changed else None)
    # ---- fold-0 additions: FedRS and frozen DINOv2
    for sc in ("S1", "S2", "S3"):
        rs, _ = v3_sel(f"{sc}/fedrs", f"grid/{sc}/fedrs")
        if rs:
            A["fold0"][f"{sc}: fedrs - fedavg"] = paired_seed(rs, v2_fold0(f"fenet5/{sc}/fedavg", f"fenet5/{sc}/fedavg"))
            A["fold0"][f"{sc}: fedbn - fedrs"] = paired_seed(v2_fold0(f"fenet5/{sc}/fedbn", f"fenet5/{sc}/fedbn"), rs)
    dino = {m: v3_sel(f"dino/{m}", f"grid/dino/{m}")[0] for m in ("local", "fedavg", "central")}
    for m, rs in dino.items():
        if rs:
            A["fold0"][f"dino {m}"] = summarise(rs)[0]
            A["fold0"][f"dino {m} aom_site1"] = aom_site1(rs)
    if dino["fedavg"] and dino["local"]:
        A["fold0"]["dino: fedavg - local"] = paired_seed(dino["fedavg"], dino["local"])
        A["fold0"]["dino: fedavg - local (site 1)"] = paired_seed(dino["fedavg"], dino["local"], "f1_site1")
    if dino["fedavg"]:
        A["fold0"]["dino fedavg - fenet5 fedavg"] = paired_seed(dino["fedavg"], v2_fold0("fenet5/S1/fedavg", "fenet5/S1/fedavg"))
    # ---- cross-site recognition and site identification without colour / borders
    for m in ("local", "fedavg", "fedbn", "fedper", "fedper_head", "fedrep", "ditto"):
        A["cross"][m] = cross_cell(m)
    A["siteid"] = {n: siteid3(n) for n in ("gray", "mask")}
    json.dump(A, open(f"{OUT}/ana_v3.json", "w"), indent=1, default=float)
    print("confirmatory (corrected repeated-CV t, Holm):")
    for n, c in A["confirmatory"].items():
        print(f"  {n:34s} d={100*c['diff']:6.1f} [{100*c['ci'][0]:5.1f},{100*c['ci'][1]:5.1f}] p={c['p']:.4f} pHolm={c['p_holm']:.4f} "
              f"n={c['n_splits']} wins={c['a_better']} MDE={100*c['mde80']:.1f}")
