"""Round-3 review analyses (stage 4). Writes OUT/ana_v4.json. Reuses the stage-3 functions unchanged.

B1  corrected repeated-CV t-test with the actual n_test/n_train of each split (the v3 analysis used the nominal
    0.25); MDE at the first Holm step; per-repeat means; fold-0 five-seed comparisons with the same correction
    (the five fold-0 splits also share training images); untouched-cohort comparisons with test-sampling variance
    added by a group bootstrap of the untouched images.
B2  confirmatory family on folds 1-4 only (configurations were selected on fold-0 validation images); fold-0 vs
    folds-1-4 means; share of a fold's test images that served as fold-0 validation images; library versions.
B3  AOM within Site 2 (AUROC among Turkish test images), validated threshold over 25 splits and on the untouched
    cohort, PPV/NPV at plausible prevalences.
B4  three-hospital scenario (S4): per-class sensitivity at Turkey and KPJ.
B5  Site-2 and site-balanced differences for the normalisation controls, shared-class and pre-trained analyses.
B6  centralised model: per-class sensitivity at each site and on the untouched cohort.
B7  predicted-class distribution at Site 2 for the DP and clipping-only models.
B8  missed Turkish AOM images against the label of the same image in the separately labelled 956-image release.
Also rewrites the whole stage-3 analysis with the actual ratio (ana_v3_corrected.json).
C1-C5  centralised training over 25 splits; DP clipping controls; FedAvg + fine-tuning; GroupNorm references;
    FedAvg E=5 x 80 rounds and FedAvgM (selected by select_v4.py).

Usage: python analyze_v4.py STAGE1_RES STAGE3_RES STAGE4_RES SELECTED_V2 SELECTED_V3 SELECTED_V4 CACHE_INDEX OUTDIR
"""
import sys, os, json, math
from collections import defaultdict, Counter
import numpy as np

R1, R3, R4, SEL2, SEL3, SEL4, IDX, OUT = sys.argv[1:9]
sys.argv = [sys.argv[0], R1, R3, SEL2, SEL3, IDX, OUT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_v3 as a3
from analyze_v3 import (load, ck, cell, arrays, run_metrics, summarise, mf1, msd, wilson, holm, runs_at, v2_fold0, v3_sel,
                        perclass_site, untouched_perclass, CLS, NC, AOM, SEEDS)
from scipy import stats
from sklearn.metrics import roc_auc_score

sel2, sel3 = a3.sel2, a3.sel3
sel4 = json.load(open(SEL4)) if os.path.exists(SEL4) else {}
idx = a3.idx
REC = idx["records"]
rng = np.random.default_rng(20261210)


# ------------------------------------------------------------------ B1: corrected test with the actual ratio
def split_ratio(d):
    return sum(d["client_ntest"]) / sum(d["client_ntrain"])


def ttest(diffs, r, m_family=1):
    d = np.asarray(diffs, float); J = len(d)
    if J < 3:
        return None
    m = d.mean(); v = d.var(ddof=1); se = math.sqrt((1 / J + r) * v) if v > 0 else 1e-12
    df = J - 1; t = m / se; p = float(2 * stats.t.sf(abs(t), df)); h = stats.t.ppf(0.975, df) * se
    out = dict(diff=float(m), ci=[float(m - h), float(m + h)], t=float(t), df=df, p=p, n_splits=J, a_better=int((d > 0).sum()),
               mde80=float((stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)) * se), sd=float(math.sqrt(v)), ratio=float(r))
    if m_family > 1:
        out["mde80_holm1"] = float((stats.t.ppf(1 - 0.025 / m_family, df) + stats.t.ppf(0.80, df)) * se)
    return out


def paired(A, B, metric="f1"):
    keys = sorted(k for k in set(A) & set(B))
    MA = {k: run_metrics(*A[k]).get(metric) for k in keys}; MB = {k: run_metrics(*B[k]).get(metric) for k in keys}
    keys = [k for k in keys if MA[k] is not None and MB[k] is not None]
    return keys, [MA[k] - MB[k] for k in keys]


def ratio_of(*cells):
    rs = [split_ratio(d) for c in cells for (d, _) in c.values()]
    return float(np.mean(rs)) if rs else 0.25


def compare4(A, B, metric="f1", m_family=1):
    keys, diffs = paired(A, B, metric)
    r = ratio_of(A, B)
    res = ttest(diffs, r, m_family)
    if not res:
        return None
    res["metric"] = metric
    res["repeat_means"] = [float(np.mean([d for k, d in zip(keys, diffs) if k[0] == s])) for s in SEEDS if any(k[0] == s for k in keys)]
    res["folds1to4"] = ttest([d for k, d in zip(keys, diffs) if k[1] != 0], r, m_family)
    res["fold0"] = ttest([d for k, d in zip(keys, diffs) if k[1] == 0], r)
    return res


def family4(items, m_family=None):
    ok = [(n, c) for n, c in items if c]
    for (n, c), ph in zip(ok, holm([c["p"] for _, c in ok])):
        c["p_holm"] = ph; c["family_size"] = len(ok)
    f14 = [(n, c["folds1to4"]) for n, c in ok if c.get("folds1to4")]
    for (n, c), ph in zip(f14, holm([c["p"] for _, c in f14])):
        c["p_holm"] = ph
    return dict(ok)


def paired_c(A, B, metric="f1"):
    """Fold-0 comparison over the five seeds with the Nadeau-Bengio correction (the five fold-0 splits overlap)."""
    keys, diffs = paired(A, B, metric)
    if len(diffs) < 2:
        return None
    d = np.array(diffs); J = len(d); r = ratio_of(A, B)
    se = math.sqrt((1 / J + r) * d.var(ddof=1)) if d.var(ddof=1) > 0 else 1e-12
    tq = stats.t.ppf(0.975, J - 1); p = float(2 * stats.t.sf(abs(d.mean() / se), J - 1))
    a = [run_metrics(*A[k]).get(metric) for k in keys]; b = [run_metrics(*B[k]).get(metric) for k in keys]
    return dict(diff=float(d.mean()), ci=[float(d.mean() - tq * se), float(d.mean() + tq * se)], p=p, n=J, a_better=int((d > 0).sum()),
                a=msd(a), b=msd(b), ratio=r, corrected=True)


# ------------------------------------------------------------------ untouched cohort: test-sampling variance
def untouched_boot(A, B, B_=2000):
    keys = sorted(set(A) & set(B))
    ea = [A[k][1].get("extra") or {} for k in keys]; eb = [B[k][1].get("extra") or {} for k in keys]
    keys = [k for k, x, z in zip(keys, ea, eb) if "untouched" in x and "untouched" in z]
    if len(keys) < 3:
        return None
    ids = np.array(A[keys[0]][1]["extra"]["untouched_ids"]); y = np.array(A[keys[0]][0]["labels_all"])[ids]
    g = np.array([REC[i]["g_0.95"] for i in ids]); ug, gi = np.unique(g, return_inverse=True)
    PA = np.stack([np.array(A[k][1]["extra"]["untouched"]).argmax(1) for k in keys])
    PB = np.stack([np.array(B[k][1]["extra"]["untouched"]).argmax(1) for k in keys])

    def f1w(w, P):  # weighted macro-F1 per split, classes present in the (weighted) reference
        out = []
        for p in P:
            fs = []
            for c in range(NC):
                t = (y == c); q = (p == c); tp = (w * (t & q)).sum(); n_t = (w * t).sum(); n_q = (w * q).sum()
                if n_t > 0:
                    fs.append(2 * tp / (n_t + n_q) if n_t + n_q else 0.0)
            out.append(np.mean(fs))
        return np.array(out)
    base = (f1w(np.ones(len(y)), PA) - f1w(np.ones(len(y)), PB))
    boots = []
    for _ in range(B_):
        cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)); w = cnt[gi].astype(float)
        boots.append((f1w(w, PA) - f1w(w, PB)).mean())
    boots = np.array(boots); r = ratio_of(A, B)
    d = base; J = len(d); se_tr = math.sqrt((1 / J + r) * d.var(ddof=1)); se_te = float(boots.std(ddof=1))
    se = math.sqrt(se_tr ** 2 + se_te ** 2)
    return dict(diff=float(d.mean()), se_training=se_tr, se_test_sampling=se_te, ci_combined=[float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
                p_combined=float(2 * stats.norm.sf(abs(d.mean() / se))), ci_boot=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                n_groups=int(len(ug)), n_images=int(len(y)), n_splits=J)


# ------------------------------------------------------------------ B3: AOM within Site 2 and thresholds
def aom_within(rs):
    au = []
    for d, c in rs.values():
        ids, y, P, site = arrays(d, c); k = site == 1; yy = (y[k] == AOM).astype(int)
        if 0 < yy.sum() < len(yy):
            au.append(float(roc_auc_score(yy, P[k][:, AOM])))
    pooled = [run_metrics(d, c).get("auc_AOM") for d, c in rs.values()]
    return dict(within_site2=msd(au), pooled=msd([p for p in pooled if p is not None]), n=len(au))


def youden(sv, yv):
    best, bj = None, -1
    for t in np.unique(sv):
        j = ((sv >= t) & (yv == 1)).sum() / yv.sum() + ((sv < t) & (yv == 0)).sum() / (len(yv) - yv.sum()) - 1
        if j > bj:
            best, bj = t, j
    return best


def threshold25(rs, site=1):
    agg = {"default": Counter(), "validated": Counter(), "untouched_default": Counter(), "untouched_validated": Counter()}
    per = defaultdict(list)
    for (seed, f), (d, c) in rs.items():
        yall = np.array(d["labels_all"]); sall = np.array(d["sites_all"])
        vi = np.array(c["val_ids"]); vp = np.array(c["val_probs"]); k = sall[vi] == site
        yv = (yall[vi][k] == AOM).astype(int)
        if yv.sum() in (0, len(yv)):
            continue
        t = youden(vp[k][:, AOM], yv)
        ti = np.array(c["test_ids"]); tp = np.array(c["test_probs"]); kt = sall[ti] == site; yt = (yall[ti][kt] == AOM).astype(int)
        sets = [("default", yt, (tp[kt].argmax(1) == AOM)), ("validated", yt, tp[kt][:, AOM] >= t)]
        e = c.get("extra") or {}
        if "untouched" in e:
            yu = (yall[np.array(e["untouched_ids"])] == AOM).astype(int); pu = np.array(e["untouched"])
            sets += [("untouched_default", yu, pu.argmax(1) == AOM), ("untouched_validated", yu, pu[:, AOM] >= t)]
        for name, yy, pp in sets:
            pp = pp.astype(int); C = Counter(tp=int(((yy == 1) & (pp == 1)).sum()), fn=int(((yy == 1) & (pp == 0)).sum()),
                                           fp=int(((yy == 0) & (pp == 1)).sum()), tn=int(((yy == 0) & (pp == 0)).sum()))
            agg[name].update(C)
            per[name].append((C["tp"] / max(C["tp"] + C["fn"], 1), C["tn"] / max(C["tn"] + C["fp"], 1)))
    out = {}
    for name, C in agg.items():
        if not per[name]:
            continue
        se_ = C["tp"] / max(C["tp"] + C["fn"], 1); sp = C["tn"] / max(C["tn"] + C["fp"], 1)
        res = dict(sens=se_, spec=sp, ppv_observed=C["tp"] / max(C["tp"] + C["fp"], 1), npv_observed=C["tn"] / max(C["tn"] + C["fn"], 1),
                   sens_range=[min(a for a, _ in per[name]), max(a for a, _ in per[name])],
                   spec_range=[min(b for _, b in per[name]), max(b for _, b in per[name])], n_runs=len(per[name]),
                   prevalence_observed=(C["tp"] + C["fn"]) / max(sum(C.values()), 1))
        for pi in (0.07, 0.20):
            res[f"ppv_at_{int(pi*100)}"] = se_ * pi / (se_ * pi + (1 - sp) * (1 - pi)) if se_ * pi + (1 - sp) * (1 - pi) > 0 else None
            res[f"npv_at_{int(pi*100)}"] = sp * (1 - pi) / (sp * (1 - pi) + (1 - se_) * pi) if sp * (1 - pi) + (1 - se_) * pi > 0 else None
        out[name] = res
    return out


# ------------------------------------------------------------------ B7: predicted classes at Site 2
def pred_dist(rs, site=1):
    cnt = Counter(); n = 0
    for d, c in rs.values():
        ids, y, P, s = arrays(d, c); p = P.argmax(1)[s == site]
        cnt.update(CLS[i] for i in p.tolist()); n += len(p)
    true = Counter()
    for d, c in list(rs.values())[:1]:
        ids, y, P, s = arrays(d, c); true.update(CLS[i] for i in y[s == site].tolist())
    return dict(pred_share={k: v / n for k, v in cnt.items()}, true_share_one_run={k: v / sum(true.values()) for k, v in true.items()}, n=n)


# ------------------------------------------------------------------ B8: missed AOM vs the 956-release label
def relabel_xtab(rs):
    L = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts", "turkey956_links.json")))["links"]
    rel2i = {r["rel"]: i for i, r in enumerate(REC) if r["source"] == "turkey"}
    by = defaultdict(list)
    for l in L:
        if l["dev_rel"] in rel2i:
            by[rel2i[l["dev_rel"]]].append(l["label_956"])
    link = {i: (Counter(v).most_common(1)[0][0], None) for i, v in by.items()}
    hits = defaultdict(lambda: [0, 0])
    for d, c in rs.values():
        ids, y, P, s = arrays(d, c); p = P.argmax(1)
        for i, yy, pp in zip(ids.tolist(), y.tolist(), p.tolist()):
            if yy == AOM:
                hits[i][0] += int(pp == AOM); hits[i][1] += 1
    tab = defaultdict(lambda: Counter())
    for i, (h, n) in hits.items():
        lab = link.get(i, ("not in 956 release", None))[0]
        lab = {"Normal": "normal", "AOM": "AOM"}.get(lab, lab)
        tab[lab]["missed_majority" if h / n < 0.5 else "detected_majority"] += 1
    return {k: dict(v) for k, v in tab.items()}


# ------------------------------------------------------------------ stage-4 cells
def sel4_runs(key):
    s = sel4.get(key)
    if not s:
        return {}, None
    root = R3 if s["dir"].startswith("v3") else R4
    stem = "" if s["name"] == "base" else f"{s['name']}_"
    return runs_at(f"{root}/{s['dir']}/{stem}s{{seed}}.json", s["round"]), s


def central_cell():
    s = sel2["fenet5/central"]; out = {}
    for seed in SEEDS:
        d = load(f"{R1}/v2/fenet5/central/{s['name']}_s{seed}.json")
        if d is not None:
            out[(seed, 0)] = (d, ck(d, s["round"]))
        for f in range(1, 5):
            d = load(f"{R4}/v4/cv/central/s{seed}_f{f}.json")
            if d is not None:
                out[(seed, f)] = (d, ck(d, s["round"]))
    return out


def s4_perclass(method):
    if method == "central":
        s = sel2.get("fenet5/S4central"); sub = "fenet5/S4central"
    else:
        s = sel2.get(f"fenet5/S4/{method}"); sub = f"fenet5/S4/{method}"
    if not s:
        return None
    rs = runs_at(f"{R1}/v2/{sub}/{s['name']}_s{{seed}}.json", s["round"])
    if not rs:
        return None
    out = {}
    for site, name in ((1, "turkey"), (2, "kpj")):
        pc = perclass_site(rs, site)
        out[name] = {c: dict(sens=pc[c]["sens"], ci=pc[c]["sens_wilson"], n=pc[c]["n_unique"], ppv=pc[c]["ppv"]) for c in ("AOM", "COM", "Normal") if c in pc}
    out["n_seeds"] = len(rs)
    return out


if __name__ == "__main__":
    A = dict(ratio={}, confirmatory={}, confirmatory_holm_mde={}, untouched_boot={}, fold0_vs_rest={}, selection_overlap={}, versions={},
             aom={}, threshold={}, s4={}, controls_site={}, shared_site={}, pretrained={}, central={}, dp_pred={}, relabel={},
             fold0_corrected={}, v4={})
    CELLS = {}
    for s in ("S1", "S2", "S3"):
        for m in ("local", "fedavg", "fedbn", "fedper", "fedrep", "fedavg_adabn", "silobn", "fedavg_gn"):
            CELLS[(s, m)] = cell(s, m)
    for m in ("local", "fedavg", "fedbn", "fedper"):
        CELLS[("shared", m)] = cell("shared", m)
    CEN = central_cell()
    # ---- B1 ratio actually used by each scenario
    for s in ("S1", "S2", "S3", "shared"):
        rs = [split_ratio(d) for m in ("local", "fedavg") for d, _ in CELLS[(s, m)].values()]
        if rs:
            A["ratio"][s] = dict(mean=float(np.mean(rs)), min=float(np.min(rs)), max=float(np.max(rs)))
    # ---- B1/B2 confirmatory family with the actual ratio; folds 1-4 only; Holm-step MDE
    conf = []
    for sc in ("S1", "S2", "S3"):
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local")):
            conf.append((f"{sc}: {a} - {b}", compare4(CELLS[(sc, a)], CELLS[(sc, b)], m_family=11)))
    for a, b in (("fedper", "local"), ("fedbn", "fedavg")):
        conf.append((f"Untouched Site 2: {a} - {b}", compare4(CELLS[("S1", a)], CELLS[("S1", b)], "f1_untouched", m_family=11)))
        A["untouched_boot"][f"{a} - {b}"] = untouched_boot(CELLS[("S1", a)], CELLS[("S1", b)])
    A["confirmatory"] = family4(conf)
    # ---- B2 fold-0 vs folds 1-4 means, selection-image overlap, versions
    for (s, m), rs in CELLS.items():
        if rs and s in ("S1", "S2", "S3"):
            f0 = [run_metrics(*v)["f1"] for k, v in rs.items() if k[1] == 0]; f14 = [run_metrics(*v)["f1"] for k, v in rs.items() if k[1] != 0]
            if f0 and f14:
                A["fold0_vs_rest"][f"{s}/{m}"] = dict(fold0=msd(f0), folds1to4=msd(f14))
    for s in ("S1", "S2", "S3"):
        rs = CELLS[(s, "fedavg")]; fr = []
        for (seed, f), (d, c) in rs.items():
            if f == 0 or (seed, 0) not in rs:
                continue
            v0 = set(rs[(seed, 0)][1]["val_ids"]); te = c["test_ids"]
            fr.append(sum(i in v0 for i in te) / len(te))
        A["selection_overlap"][s] = msd(fr)
    vv = Counter()
    for (s, m), rs in CELLS.items():
        for (seed, f), (d, c) in rs.items():
            v = d.get("versions") or {}
            vv[("fold0" if f == 0 else "folds1-4", v.get("torch"), v.get("sklearn"), v.get("numpy"))] += 1
    A["versions"] = [dict(split=k[0], torch=k[1], sklearn=k[2], numpy=k[3], n_runs=n) for k, n in vv.items()]
    # ---- B3 AOM within Site 2, thresholds over 25 splits and on the untouched cohort
    for m in ("local", "fedavg", "fedbn", "fedper", "fedrep"):
        if CELLS[("S1", m)]:
            A["aom"][m] = aom_within(CELLS[("S1", m)])
            A["threshold"][m] = threshold25(CELLS[("S1", m)])
    if CEN:
        A["aom"]["central"] = aom_within(CEN); A["threshold"]["central"] = threshold25(CEN)
    # ---- B4 S4 per class
    for m in ("local", "fedavg", "fedbn", "fedper", "central"):
        A["s4"][m] = s4_perclass(m)
    # ---- B5 Site-2 / site-balanced differences for controls, shared classes and pre-trained backbones
    for sc in ("S1", "S2", "S3"):
        for c_ in ("silobn", "fedavg_gn", "fedavg_adabn"):
            for a, b in ((c_, "fedavg"), ("fedbn", c_)):
                A["controls_site"][f"{sc}: {a} - {b}"] = {met: compare4(CELLS[(sc, a)], CELLS[(sc, b)], met) for met in ("f1_site1", "f1_sitebal")}
    for a, b in (("fedbn", "fedavg"), ("fedper", "local")):
        A["shared_site"][f"{a} - {b}"] = {met: compare4(CELLS[("shared", a)], CELLS[("shared", b)], met) for met in ("f1_site1", "f1_sitebal")}
    for a, b in (("fedbn", "fedavg"), ("fedper", "local"), ("fedavg", "local")):
        RA = v2_fold0(f"mnv3/S1/{a}", f"mnv3/S1/{a}"); RB = v2_fold0(f"mnv3/S1/{b}", f"mnv3/S1/{b}")
        if RA and RB:
            A["pretrained"][f"mnv3 S1: {a} - {b}"] = {met: paired_c(RA, RB, met) for met in ("f1", "f1_site1", "f1_sitebal")}
    # ---- B6 / C1 centralised training
    if CEN:
        A["central"]["n_splits"] = len(CEN)
        A["central"]["cell"] = summarise(CEN)[0]
        A["central"]["perclass"] = {f"site{k}": perclass_site(CEN, k) for k in (0, 1)}
        A["central"]["untouched_perclass"] = untouched_perclass(CEN)
        for m in ("local", "fedavg", "fedbn", "fedper"):
            for met in ("f1", "f1_site0", "f1_site1", "f1_sitebal", "f1_untouched"):
                A["central"][f"central - {m} {met}"] = compare4(CEN, CELLS[("S1", m)], met)
    # ---- fold-0 comparisons re-done with the correction
    for k, v in (("long", "long"),):
        for sc in ("S1", "S2", "S3"):
            for m in ("fedavg", "fedbn", "fedprox"):
                rs, s3 = v3_sel(f"long/{sc}/{m}", f"long/{sc}/{m}")
                if rs:
                    A["fold0_corrected"][f"long {sc}/{m} - 40 rounds"] = paired_c(rs, v2_fold0(f"fenet5/{sc}/{m}", f"fenet5/{sc}/{m}"))
    for sc in ("S1", "S2", "S3"):
        rs, _ = v3_sel(f"{sc}/fedrs", f"grid/{sc}/fedrs")
        if rs:
            A["fold0_corrected"][f"{sc}: fedrs - fedavg"] = paired_c(rs, v2_fold0(f"fenet5/{sc}/fedavg", f"fenet5/{sc}/fedavg"))
            A["fold0_corrected"][f"{sc}: fedbn - fedrs"] = paired_c(v2_fold0(f"fenet5/{sc}/fedbn", f"fenet5/{sc}/fedbn"), rs)
    dino = {m: v3_sel(f"dino/{m}", f"grid/dino/{m}")[0] for m in ("local", "fedavg", "central")}
    if dino["fedavg"] and dino["local"]:
        A["fold0_corrected"]["dino: fedavg - local"] = paired_c(dino["fedavg"], dino["local"])
        A["fold0_corrected"]["dino: fedavg - local (site 1)"] = paired_c(dino["fedavg"], dino["local"], "f1_site1")
    for e in ("eps2", "eps4", "eps8"):
        rs, _ = v3_sel(f"dp/fedavg_own/{e}", "dp/fedavg_own")
        if rs:
            A["fold0_corrected"][f"dp fedavg_own - local {e}"] = paired_c(rs, v2_fold0(f"dp/local/{e}", "dp/local"))
            A["fold0_corrected"][f"dp fedavg_own - fedavg {e}"] = paired_c(rs, v2_fold0(f"dp/fedavg/{e}", "dp/fedavg"))
    # ---- B7 predicted-class distribution at Site 2 (DP)
    for m in ("fedavg", "local"):
        for e in ("eps0", "eps2", "eps8"):
            rs = v2_fold0(f"dp/{m}/{e}", f"dp/{m}")
            if rs:
                A["dp_pred"][f"{m} {e}"] = pred_dist(rs)
        rs, _ = v3_sel(f"dp/{m}/clip", f"dp/{m}")
        if rs:
            A["dp_pred"][f"{m} clip-only (v3)"] = pred_dist(rs)
    # ---- B8 relabel cross-tab
    for m in ("local", "fedbn", "fedper"):
        A["relabel"][m] = relabel_xtab(CELLS[("S1", m)])
    # ---- C2-C5 stage-4 runs
    V = A["v4"]
    for m in ("fedavg", "local"):
        nonpriv = v2_fold0(f"dp/{m}/eps0", f"dp/{m}")
        for tag in ("C0.1", "C1", "C10", "noclip"):
            rs, s = sel4_runs(f"dp/{m}/{tag}")
            if rs:
                V[f"dp {m} {tag}"] = dict(sel=f"{s['name']}@{s['round']}", cell=a3.dp_cell(rs), pred=pred_dist(rs),
                                          vs_nonprivate=paired_c(rs, nonpriv), vs_nonprivate_site1=paired_c(rs, nonpriv, "f1_site1"))
    F = {m: v2_fold0(f"fenet5/S1/{m}", f"fenet5/S1/{m}") for m in ("local", "fedavg", "fedbn", "fedper")}
    for key, label in (("ft/S1", "fedavg_ft"), ("fedavgm/S1", "fedavgm"), ("e5r80/S1/fedavg", "fedavg_e5r80"), ("gn/S1/local", "gn_local"), ("gn/central", "gn_central")):
        rs, s = sel4_runs(key)
        if not rs:
            continue
        V[label] = dict(sel=f"{s['name']}@{s['round']}", cell=summarise(rs)[0], aom_site1=a3.aom_site1(rs))
        for m, R in F.items():
            if R and label != "gn_central":
                V[f"{label} - {m}"] = {met: paired_c(rs, R, met) for met in ("f1", "f1_site1", "f1_untouched")}
        if label == "fedavg_ft":
            e = [c.get("extra") or {} for _, c in rs.values()]
            V[label]["kpj_ft"] = msd([mf1(np.array(d["labels_all"])[np.array(c["extra"]["kpj_test_ids"])], np.array(c["extra"]["kpj_ft"]).argmax(1))
                                      for d, c in rs.values() if c.get("extra") and "kpj_ft" in c["extra"]])
            # cross-site recognition, as tab:cross: each client's fine-tuned model on the other site's test images
            Lx = {0: [], 1: []}; aomx = dict(tp=0, n=0)
            for d, c in rs.values():
                ex = c.get("extra") or {}
                for k in (0, 1):
                    if f"cross_site{k}" not in ex:
                        continue
                    ids = np.array(ex[f"cross_site{k}_ids"]); y = np.array(d["labels_all"])[ids]; p = np.array(ex[f"cross_site{k}"]).argmax(1)
                    Lx[k].append(mf1(y, p))
                    if k == 0:
                        mm = y == a3.AOM; aomx["tp"] += int((p[mm] == a3.AOM).sum()); aomx["n"] += int(mm.sum())
            V[label]["cross"] = dict(chile_model_on_turkey_f1=msd(Lx[0]), turkey_model_on_chile_f1=msd(Lx[1]), chile_model_turkish_aom=aomx)
    gnF = v3_sel("S1/fedavg_gn", "grid/S1/fedavg_gn")[0]
    for lab in ("gn_local", "gn_central"):
        rs, _ = sel4_runs({"gn_local": "gn/S1/local", "gn_central": "gn/central"}[lab])
        if rs and gnF:
            V[f"fedavg_gn - {lab}"] = {met: paired_c(gnF, rs, met) for met in ("f1", "f1_site1")}
            V[f"fedbn - {lab}"] = {met: paired_c(F["fedbn"], rs, met) for met in ("f1", "f1_site1")}

    # ---- the whole stage-3 analysis again, with the actual n_test/n_train in every corrected test and the
    #      correction also applied to the five-seed fold-0 comparisons (written as ana_v3_corrected.json)
    import textwrap

    def compare_actual(A_, B_, metric="f1"):
        keys, diffs = paired(A_, B_, metric)
        if len(keys) < 3:
            return None
        res = a3.corrected_t(diffs, ratio_of(A_, B_))
        if res:
            res["metric"] = metric; res["ratio"] = ratio_of(A_, B_)
            res["repeat_means"] = [float(np.mean([d for k, d in zip(keys, diffs) if k[0] == s])) for s in SEEDS if any(k[0] == s for k in keys)]
            res["fold0_only"] = a3.corrected_t([d for k, d in zip(keys, diffs) if k[1] == 0], ratio_of(A_, B_))
        return res
    a3.compare = compare_actual
    a3.paired_seed = paired_c
    main_src = open(a3.__file__).read().split('if __name__ == "__main__":', 1)[1]
    exec(textwrap.dedent(main_src), a3.__dict__)
    os.replace(f"{OUT}/ana_v3.json", f"{OUT}/ana_v3_corrected.json")
    json.dump(A, open(f"{OUT}/ana_v4.json", "w"), indent=1, default=float)
    print("ratio:", {k: round(v["mean"], 3) for k, v in A["ratio"].items()})
    for n, c in A["confirmatory"].items():
        f = c["folds1to4"]
        print(f"  {n:34s} d={100*c['diff']:6.1f} [{100*c['ci'][0]:5.1f},{100*c['ci'][1]:5.1f}] p={c['p']:.4f} pHolm={c['p_holm']:.4f} "
              f"MDE={100*c['mde80']:.1f}/{100*c['mde80_holm1']:.1f} | f1-4: d={100*f['diff']:5.1f} pHolm={f['p_holm']:.3f}")
