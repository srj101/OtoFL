"""Analysis of the v2 runs (PROTOCOL_v2.md section 8). Writes OUT/ana_v2.json with every number the
revised paper reports; tables_v2.py turns it into LaTeX.

Every model is scored at the configuration and checkpoint chosen on validation data by select_v2.py.
Stage-2 runs (fixed configurations) use the checkpoint chosen for the stage-1 key they derive from.

Usage: python analyze_v2.py STAGE1_RES STAGE2_RES SELECTED_JSON CACHE_INDEX_JSON OUTDIR
"""
import sys, os, json
from collections import defaultdict
import numpy as np
from scipy import stats
from sklearn.metrics import matthews_corrcoef, roc_auc_score

R1, R2, SEL, IDX, OUT = sys.argv[1:6]
os.makedirs(OUT, exist_ok=True)
sel = json.load(open(SEL))
idx = json.load(open(IDX))
CLS = idx["classes"]; NC = len(CLS)
REC = idx["records"]
GROUPS = {g: np.array([f'{r["source"]}:{r[g]}' for r in REC]) for g in ("g_0.95", "g_0.967", "g_0.93", "g_hash")}
SEEDS = [100, 101, 102, 103, 104]
B_CONF, B_EXPL = (50, 50) if os.environ.get("QUICK") else (10000, 2000)
SITE_NAMES = {"S1": ["Chile", "Turkey"], "S4": ["Chile", "Turkey", "KPJ"]}


# ------------------------------------------------------------------ metrics
def cmat(y, p):
    return np.bincount(np.asarray(y) * NC + np.asarray(p), minlength=NC * NC).reshape(NC, NC)


def f1_cm(C):
    tp = np.diag(C).astype(float); fp = C.sum(0) - tp; fn = C.sum(1) - tp
    pres = C.sum(1) > 0
    f = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    return float(f[pres].mean()) if pres.any() else np.nan


def bacc_cm(C):
    pres = C.sum(1) > 0
    return float((np.diag(C)[pres] / C.sum(1)[pres]).mean()) if pres.any() else np.nan


def mf1(y, p):
    return f1_cm(cmat(y, p))


def bacc(y, p):
    return bacc_cm(cmat(y, p))


def mcc(y, p):
    return float(matthews_corrcoef(y, p)) if len(set(np.asarray(y).tolist())) > 1 else np.nan


def counts(y, p, c):
    y = np.asarray(y); p = np.asarray(p)
    return dict(tp=int(((y == c) & (p == c)).sum()), fn=int(((y == c) & (p != c)).sum()),
                fp=int(((y != c) & (p == c)).sum()), tn=int(((y != c) & (p != c)).sum()))


def rates(L):
    tp, fn, fp, tn = (sum(c[k] for c in L) for k in ("tp", "fn", "fp", "tn"))
    f = lambda a, b: (a / (a + b)) if (a + b) else None
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, sens=f(tp, fn), spec=f(tn, fp), ppv=f(tp, fp), npv=f(tn, fn))


def msd(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return [None, None, 0]
    return [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)]


# ------------------------------------------------------------------ loading
_cache = {}
def load(p):
    if p not in _cache:
        _cache[p] = json.load(open(p)) if os.path.exists(p) else None
    return _cache[p]


def ck(d, rnd):
    return next(c for c in d["ckpts"] if c["round"] == rnd)


def runs_for(key, seeds=SEEDS):
    """{seed: (run, checkpoint)} for a stage-1 key at its selected configuration and checkpoint."""
    s = sel[key]; out = {}
    for seed in seeds:
        if key.startswith("dp/"):
            p = f"{R1}/v2/dp/{key.split('/')[1]}/{s['name']}_s{seed}.json"
        else:
            p = f"{R1}/v2/{key}/{s['name']}_s{seed}.json"
        d = load(p)
        if d is not None:
            out[seed] = (d, ck(d, s["round"]))
    return out


def runs_s2(name, ref_key):
    """Stage-2 runs v2s2/<name>_s<seed>, scored at the checkpoint selected for ref_key."""
    out = {}
    for seed in SEEDS:
        d = load(f"{R2}/v2s2/{name}_s{seed}.json")
        if d is not None and ref_key in sel:
            out[seed] = (d, ck(d, sel[ref_key]["round"]))
    return out


def test_arrays(d, c):
    ids = np.array(c["test_ids"]); y = np.array(d["labels_all"])[ids]
    p = np.array(c["test_probs"]).argmax(1); site = np.array(d["sites_all"])[ids]
    return ids, y, p, site


# ------------------------------------------------------------------ description of one model
def describe(rs):
    if not rs:
        return None
    per, cms = {}, defaultdict(lambda: np.zeros((NC, NC), int))
    clients = None
    for seed, (d, c) in rs.items():
        ids, y, p, site = test_arrays(d, c)
        m = dict(acc=float((y == p).mean()), bacc=bacc(y, p), f1=mf1(y, p), mcc=mcc(y, p))
        for s in sorted(set(site.tolist())):
            k = site == s
            m[f"f1_site{s}"] = mf1(y[k], p[k]); m[f"bacc_site{s}"] = bacc(y[k], p[k])
            m[f"acc_site{s}"] = float((y[k] == p[k]).mean()); m[f"mcc_site{s}"] = mcc(y[k], p[k])
            m[f"n_site{s}"] = int(k.sum())
            cms[s] += cmat(y[k], p[k])
        sk = [k for k in m if k.startswith("f1_site")]
        m["f1_sitebal"] = float(np.mean([m[k] for k in sk])); m["bacc_sitebal"] = float(np.mean([m[k.replace("f1", "bacc")] for k in sk]))
        K = len(d["client_site"])
        if K > len(set(d["client_site"])) and d["client_site"][0] != -1:
            accs, f1s, off = [], [], 0
            for n in d["client_ntest"]:
                if n:
                    yy, pp = y[off:off + n], p[off:off + n]
                    accs.append(float((yy == pp).mean())); f1s.append(mf1(yy, pp))
                off += n
            m["client_worst_acc"] = min(accs); m["client_bal_acc"] = float(np.mean(accs)); m["client_bal_f1_own"] = float(np.mean(f1s))
            if "site_probs" in c:
                cf = []
                for k, sp in enumerate(c["site_probs"]):
                    st = np.array(d["site_test_ids"][str(d["client_site"][k])])
                    cf.append(mf1(np.array(d["labels_all"])[st], np.array(sp).argmax(1)))
                m["client_bal_f1_common"] = float(np.mean(cf)); m["client_worst_f1_common"] = float(np.min(cf))
            if clients is None:
                clients = dict(site=d["client_site"], ntrain=d["client_ntrain"], nval=d["client_nval"], ntest=d["client_ntest"],
                               classes=d.get("client_classes"))
        per[seed] = m
    keys = sorted(set().union(*[set(v) for v in per.values()]))
    agg = {k: msd([per[s].get(k) for s in per]) for k in keys}
    pc = {}
    for s, C in cms.items():
        pc[f"site{s}"] = {CLS[i]: dict(tp=int(C[i, i]), fn=int(C[i].sum() - C[i, i]), fp=int(C[:, i].sum() - C[i, i]),
                                       tn=int(C.sum() - C[i].sum() - C[:, i].sum() + C[i, i])) for i in range(NC) if C[i].sum() > 0}
        for v in pc[f"site{s}"].values():
            v.update({k: x for k, x in rates([v]).items() if k in ("sens", "spec", "ppv", "npv")})
    return dict(n_seeds=len(per), seeds=sorted(per), per_seed=per, mean_sd=agg, perclass_summed=pc,
                confusion_summed={f"site{s}": C.tolist() for s, C in cms.items()}, clients=clients)


# ------------------------------------------------------------------ paired two-level bootstrap
def boot(data, nboot, seed=2026):
    """data: per seed (y, a, b, site, group). Statistic: mean over seeds of macroF1(a) - macroF1(b).
    Resample seeds with replacement, then groups with replacement within each site."""
    rng = np.random.default_rng(seed)
    obs = np.array([mf1(y, a) - mf1(y, b) for y, a, b, _, _ in data])
    members = []
    for y, a, b, st, g in data:
        per_site = []
        for s in sorted(set(st.tolist())):
            k = np.where(st == s)[0]
            gs, inv = np.unique(g[k], return_inverse=True)
            per_site.append([k[inv == j] for j in range(len(gs))])
        members.append(per_site)
    bs = np.empty(nboot)
    for t in range(nboot):
        vals = []
        for j in rng.integers(0, len(data), len(data)):
            y, a, b, _, _ = data[j]
            ix = np.concatenate([np.concatenate([m[i] for i in rng.integers(0, len(m), len(m))]) for m in members[j]])
            vals.append(f1_cm(cmat(y[ix], a[ix])) - f1_cm(cmat(y[ix], b[ix])))
        bs[t] = np.mean(vals)
    est = float(obs.mean())
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1.0 / nboot))
    tci = stats.t.interval(0.95, len(obs) - 1, loc=est, scale=stats.sem(obs)) if len(obs) > 2 else (np.nan, np.nan)
    return dict(diff=est, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p=p, nboot=nboot,
                n_seeds=len(obs), seed_diffs=[float(x) for x in obs], seed_t_ci=[float(tci[0]), float(tci[1])],
                a_better=int((obs > 0).sum()))


def paired_test(A, B, site_only=None, grp="g_0.95"):
    seeds = sorted(set(A) & set(B)); data = []
    for s in seeds:
        dA, cA = A[s]; dB, cB = B[s]
        iA, yA, pA, sA = test_arrays(dA, cA); iB, yB, pB, sB = test_arrays(dB, cB)
        if set(iA.tolist()) != set(iB.tolist()):
            return None
        o = {i: j for j, i in enumerate(iB)}; perm = np.array([o[i] for i in iA])
        k = np.ones(len(iA), bool) if site_only is None else (sA == site_only)
        data.append((yA[k], pA[k], pB[perm][k], sA[k], GROUPS[grp][iA[k]]))
    return data


def paired_extra(A, B, field):
    """Untouched cohort or KPJ test half: field is 'untouched' or a kpj_* key."""
    data = []
    for s in sorted(set(A) & set(B)):
        eA, eB = A[s][1].get("extra") or {}, B[s][1].get("extra") or {}
        fa = field if field in eA else None; fb = field if field in eB else None
        if fa is None or fb is None:
            return None
        idk = "untouched_ids" if field == "untouched" else "kpj_test_ids"
        ia, ib = np.array(eA[idk]), np.array(eB[idk])
        assert (ia == ib).all()
        y = np.array(A[s][0]["labels_all"])[ia]
        data.append((y, np.array(eA[field]).argmax(1), np.array(eB[field]).argmax(1), np.zeros(len(y), int), GROUPS["g_0.95"][ia]))
    return data


def compare(A, B, nboot=B_EXPL, site_only=None, field=None, grp="g_0.95"):
    data = paired_extra(A, B, field) if field else paired_test(A, B, site_only, grp)
    return boot(data, nboot) if data else None


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run_max = 0
    for r, i in enumerate(order):
        run_max = max(run_max, (m - r) * ps[i]); adj[i] = min(1.0, run_max)
    return adj.tolist()


# ------------------------------------------------------------------ external cohorts
def extra_eval(rs):
    out = defaultdict(list)
    for seed, (d, c) in rs.items():
        e = c.get("extra") or {}
        yall = np.array(d["labels_all"])
        for f in [k for k in e if k == "untouched" or (k.startswith("kpj_") and k != "kpj_test_ids")]:
            ids = np.array(e["untouched_ids" if f == "untouched" else "kpj_test_ids"]); y = yall[ids]; p = np.array(e[f]).argmax(1)
            out[f].append(dict(f1=mf1(y, p), bacc=bacc(y, p), acc=float((y == p).mean()), n=len(y),
                               counts={CLS[i]: counts(y, p, i) for i in sorted(set(y.tolist()))}))
    res = {}
    for f, L in out.items():
        res[f] = dict(f1=msd([m["f1"] for m in L]), bacc=msd([m["bacc"] for m in L]), acc=msd([m["acc"] for m in L]), n=L[0]["n"],
                      perclass_summed={c: rates([m["counts"][c] for m in L if c in m["counts"]]) for c in CLS if any(c in m["counts"] for m in L)})
    return res


def threshold_aom(rs, site=1):
    """AOM-vs-rest decision at Site 2: threshold chosen on validation predictions (Youden), applied once to test."""
    dflt, thr, ts = [], [], []
    for seed, (d, c) in rs.items():
        yall = np.array(d["labels_all"]); sall = np.array(d["sites_all"])
        vi = np.array(c["val_ids"]); vp = np.array(c["val_probs"]); k = sall[vi] == site
        yv = (yall[vi][k] == 2).astype(int); sv = vp[k][:, 2]
        if yv.sum() == 0 or yv.sum() == len(yv):
            continue
        best, bj = None, -1
        for t in np.unique(sv):
            j = ((sv >= t) & (yv == 1)).sum() / yv.sum() + ((sv < t) & (yv == 0)).sum() / (len(yv) - yv.sum()) - 1
            if j > bj:
                best, bj = t, j
        ts.append(float(best))
        ti = np.array(c["test_ids"]); tp = np.array(c["test_probs"]); kt = sall[ti] == site
        yt = (yall[ti][kt] == 2).astype(int)
        dflt.append(counts(yt, (tp[kt].argmax(1) == 2).astype(int), 1)); thr.append(counts(yt, (tp[kt][:, 2] >= best).astype(int), 1))
    return dict(default=rates(dflt), validated=rates(thr), thresholds=ts, n_seeds=len(ts))


def resources(rs):
    L = []
    for seed, (d, c) in rs.items():
        r = d["resources"]; K = len(d["client_site"]); a = d["args"]
        frac = c["round"] / a["rounds"]
        L.append(dict(exposures=c["exposures"], steps=c["steps"], MB_up=r["bytes_up"] * frac / 2**20, MB_down=r["bytes_down"] * frac / 2**20,
                      shared=r["shared_params"], local=r["local_params"], trainable=r["trainable_params"], total=r["total_params"],
                      time_s_full=d["time_s"], E=a["local_epochs"], lr=a["lr"], rounds_used=c["round"], rounds_run=a["rounds"], K=K,
                      bs=a.get("bs"), peak_mem_MB=r.get("peak_mem_MB")))
    return {k: (float(np.mean([l[k] for l in L])) if isinstance(L[0][k], (int, float)) else L[0][k]) for k in L[0]} if L else {}


def dp_summary(rs):
    eps, sig, q, steps = [], [], [], []
    for seed, (d, c) in rs.items():
        if d.get("eps_spent"):
            eps.append(d["eps_spent"]); sig.append(d["sigma"])
            q.append([min(1.0, d["args"]["bs"] / n) for n in d["client_ntrain"]]); steps.append(d["resources"]["steps"])
    if not eps:
        return None
    return dict(eps_spent_per_client=np.mean(eps, 0).tolist(), eps_spent_max=float(np.max(eps)), sigma_per_client=np.mean(sig, 0).tolist(),
                sampling_rate_per_client=np.mean(q, 0).tolist(), total_steps=float(np.mean(steps)), delta=1e-4)


def siteid(name):
    L = []
    for seed in SEEDS:
        d = load(f"{R1}/v2/siteid/{name}_s{seed}.json")
        if d is None:
            continue
        c = d["ckpts"][-1]; ids = np.array(c["test_ids"]); y = np.array(d["labels_all"])[ids]; pr = np.array(c["test_probs"])
        L.append(dict(auc=float(roc_auc_score(y, pr[:, 1])), bacc=float(bacc(y, pr.argmax(1))), n=len(y)))
    return dict(auc=msd([l["auc"] for l in L]), bacc=msd([l["bacc"] for l in L]), n=L[0]["n"] if L else 0, n_seeds=len(L), checkpoint="final (round 40)")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    A = dict(describe={}, resources={}, extra={}, threshold={}, dp={}, confirmatory={}, exploratory={}, stage2={}, siteid={})
    stage1 = sorted(k for k in sel)
    RS = {k: runs_for(k) for k in stage1}
    for k in stage1:
        A["describe"][k] = describe(RS[k]); A["resources"][k] = resources(RS[k])
        if any((c.get("extra") or {}) for _, c in RS[k].values()):
            A["extra"][k] = extra_eval(RS[k])
        if k.startswith(("fenet5/S", "mnv3/S", "fenet5/central", "mnv3/central")) or k.startswith("dp/"):
            A["threshold"][k] = threshold_aom(RS[k])
        if k.startswith("dp/"):
            A["dp"][k] = dp_summary(RS[k])
        A["describe"][k]["selected"] = sel[k]

    # confirmatory family (11 comparisons, Holm)
    conf = []
    for sc in ("S1", "S2", "S3"):
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local")):
            conf.append((f"{sc}: {a} - {b}", compare(RS[f"fenet5/{sc}/{a}"], RS[f"fenet5/{sc}/{b}"], nboot=B_CONF)))
    for a, b in (("fedper", "local"), ("fedbn", "fedavg")):
        conf.append((f"Untouched Site 2: {a} - {b}", compare(RS[f"fenet5/S1/{a}"], RS[f"fenet5/S1/{b}"], nboot=B_CONF, field="untouched")))
    ok = [(n, c) for n, c in conf if c]
    for (n, c), ph in zip(ok, holm([c["p"] for _, c in ok])):
        c["p_holm"] = ph; c["family_size"] = len(ok)
    A["confirmatory"] = dict(ok)

    # exploratory (unadjusted)
    E = {}
    def ex(name, a, b, **kw):
        if a in RS and b in RS and RS[a] and RS[b]:
            r = compare(RS[a], RS[b], **kw)
            if r:
                E[name] = r
    methods = ["local", "fedprox", "scaffold", "scaffold_m", "fedbn", "otofl", "fedper", "fedper_head", "fedrep", "ditto", "fedla"]
    for sc in ("S1", "S2", "S3"):
        for m in methods:
            ex(f"fenet5 {sc}: {m} - fedavg", f"fenet5/{sc}/{m}", f"fenet5/{sc}/fedavg")
        for m in ("fedbn", "fedper", "ditto", "fedrep", "fedper_head", "otofl"):
            ex(f"fenet5 {sc}: {m} - local", f"fenet5/{sc}/{m}", f"fenet5/{sc}/local")
        ex(f"fenet5 {sc}: otofl - fedbn", f"fenet5/{sc}/otofl", f"fenet5/{sc}/fedbn")
        ex(f"fenet5 {sc}: fedper - fedper_head", f"fenet5/{sc}/fedper", f"fenet5/{sc}/fedper_head")
        ex(f"fenet5 {sc}: central - fedper", "fenet5/central", f"fenet5/{sc}/fedper")
        ex(f"fenet5 {sc}: central - local", "fenet5/central", f"fenet5/{sc}/local")
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local"), ("fedavg", "local")):
            ex(f"mnv3 {sc}: {a} - {b}", f"mnv3/{sc}/{a}", f"mnv3/{sc}/{b}")
        ex(f"mnv3 {sc}: central - fedper", "mnv3/central", f"mnv3/{sc}/fedper")
        for m in ("local", "fedavg", "fedbn", "fedper"):
            ex(f"{sc} {m}: mnv3 - fenet5", f"mnv3/{sc}/{m}", f"fenet5/{sc}/{m}")
        for s in (0, 1):
            for a, b in (("fedbn", "fedavg"), ("fedper", "local"), ("fedper", "fedbn")):
                ex(f"fenet5 {sc} site{s}: {a} - {b}", f"fenet5/{sc}/{a}", f"fenet5/{sc}/{b}", site_only=s)
    for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local"), ("fedavg", "local")):
        ex(f"S4: {a} - {b}", f"fenet5/S4/{a}", f"fenet5/S4/{b}")
        for s in (0, 1, 2):
            ex(f"S4 site{s}: {a} - {b}", f"fenet5/S4/{a}", f"fenet5/S4/{b}", site_only=s)
    ex("S4: central - fedper", "fenet5/S4central", "fenet5/S4/fedper")
    for m in ("local", "fedbn", "fedper", "otofl", "ditto", "fedrep"):
        ex(f"Untouched: {m} - fedavg", f"fenet5/S1/{m}", "fenet5/S1/fedavg", field="untouched")
    ex("Untouched: central - fedper", "fenet5/central", "fenet5/S1/fedper", field="untouched")
    ex("Untouched: central - local", "fenet5/central", "fenet5/S1/local", field="untouched")
    for e in (0, 2, 4, 8):
        ex(f"DP eps{e}: fedavg - local", f"dp/fedavg/eps{e}", f"dp/local/eps{e}")
        for s in (0, 1):
            ex(f"DP eps{e} site{s}: fedavg - local", f"dp/fedavg/eps{e}", f"dp/local/eps{e}", site_only=s)
    A["exploratory"] = E

    # stage 2
    S2 = {}
    if os.path.isdir(f"{R2}/v2s2"):
        for a in ("0.1", "1.0"):
            for m in ("local", "fedavg", "fedbn", "fedper", "ditto"):
                S2[f"alpha{a}/{m}"] = (f"alpha{a}/{m}", f"fenet5/S2/{m}")
        for m in ("local", "fedavg", "fedbn", "fedper"):
            S2[f"shared/{m}"] = (f"shared/{m}", f"fenet5/S1/{m}")
        S2["shared/central"] = ("shared/central", "fenet5/central")
        for fl in ("gray", "mask", "g_0.967", "g_0.93"):
            S2[f"{fl}/central"] = (f"{fl}/central", "fenet5/central")
            for m in (("local", "fedbn", "fedper") if fl in ("gray", "mask") else ("local", "fedavg", "fedbn", "fedper")):
                S2[f"{fl}/{m}"] = (f"{fl}/{m}", f"fenet5/S1/{m}")
        RS2 = {k: runs_s2(n, ref) for k, (n, ref) in S2.items()}
        A["stage2"]["describe"] = {k: describe(v) for k, v in RS2.items() if v}
        A["stage2"]["extra"] = {k: extra_eval(v) for k, v in RS2.items() if v and any((c.get("extra") or {}) for _, c in v.values())}
        E2 = {}
        def ex2(name, A_, B_, **kw):
            if A_ and B_:
                r = compare(A_, B_, **kw)
                if r:
                    E2[name] = r
        for a in ("0.1", "1.0"):
            for m in ("fedbn", "fedper", "ditto"):
                ex2(f"alpha{a}: {m} - fedavg", RS2.get(f"alpha{a}/{m}"), RS2.get(f"alpha{a}/fedavg"))
                ex2(f"alpha{a}: {m} - local", RS2.get(f"alpha{a}/{m}"), RS2.get(f"alpha{a}/local"))
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local"), ("central", "fedper"), ("central", "local")):
            ex2(f"shared: {a} - {b}", RS2.get(f"shared/{a}"), RS2.get(f"shared/{b}"))
        for fl in ("gray", "mask"):
            for m in ("central", "local", "fedbn", "fedper"):
                ref = "fenet5/central" if m == "central" else f"fenet5/S1/{m}"
                ex2(f"{fl}: colour - {fl} ({m})", RS[ref], RS2.get(f"{fl}/{m}"))
            ex2(f"{fl}: fedper - local", RS2.get(f"{fl}/fedper"), RS2.get(f"{fl}/local"))
        for g in ("g_0.967", "g_0.93"):
            for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local")):
                ex2(f"{g}: {a} - {b}", RS2.get(f"{g}/{a}"), RS2.get(f"{g}/{b}"), grp=g)
        A["stage2"]["exploratory"] = E2
    A["siteid"] = {n: siteid(n) for n in ("all", "shared")}
    cpath = f"{R1}/color/shortcut_color.json"
    if os.path.exists(cpath):
        A["color"] = json.load(open(cpath))
    json.dump(A, open(f"{OUT}/ana_v2.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("written", f"{OUT}/ana_v2.json", "confirmatory:")
    for n, c in A["confirmatory"].items():
        print(f"  {n:34s} {100*c['diff']:+.1f} [{100*c['ci'][0]:+.1f}, {100*c['ci'][1]:+.1f}] p={c['p']:.4f} holm={c['p_holm']:.4f} seeds+={c['a_better']}/{c['n_seeds']}")
