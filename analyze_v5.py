"""Round-4 review analyses (stage 5). Writes OUT/ana_v5.json. Reuses the stage-3/4 functions unchanged.

Re-analyses of saved predictions (no training):
B1  selection-clean checks: confirmatory family on fold 0 only (J=5, corrected) and on folds 1-4 after removing
    each repeat's fold-0 validation images (of both compared methods) from the test sets.
B2  pre-specified per-repeat check: paired t over the five repeat means (4 df), Holm over the family.
B3  operating point at Site 2: per-split Youden thresholds (median, IQR, range), per-split sensitivity and
    specificity, pooled 2x2 counts, Wilson intervals on effective (unique-image) counts, PPV/NPV at 5, 7 and 20%
    prevalence, and one threshold fixed across splits (median of the validated thresholds).
B4  S4 with the J=5 correction; KPJ after fine-tuning: method minus fine-tuned local, paired by seed.
B5  untouched-cohort comparisons: combined interval with a t quantile, training term with r = 0 and r = 0.31.
B6  library versions and GPU types of every run used, including the centralised folds 1-4 runs.
B7  fold 0 against folds 1-4 for each confirmatory contrast (Welch two-sample t on the split differences).
B8  GroupNorm decomposition: federation penalty with BN and with GN, against local and pooled training.
B9  matched budget: FedBN at 80 rounds against FedAvg E=5 at 80 rounds.
B10 relabelling: linked 956-release copies (all AOM / mixed / none AOM) by detection; sensitivity on all-AOM images.
B11 untouched-cohort AOM AUROC; KPJ majority-class and stratified-random references; NPV of a "Normal" output;
    untouched-cohort per-class sensitivity (earwax included).
New runs (stage 5, selected by select_v5.py):
C1  pooled model + per-site fine-tuning;  C2/C3 clipping grid, DP at C=10, clipping statistics;
C4  FedAvg + fine-tuning grid;  C5 FedAvgM variants;  C6 KPJ: every local model adapted, KPJ-only references.

Usage: python analyze_v5.py STAGE1_RES STAGE3_RES STAGE4_RES STAGE5_RES SELECTED_V2 SELECTED_V3 SELECTED_V5 CACHE_INDEX OUTDIR
"""
import sys, os, json, math
from collections import defaultdict, Counter
import numpy as np

R1, R3, R4, R5, SEL2, SEL3, SEL5, IDX, OUT = sys.argv[1:10]
os.makedirs(OUT, exist_ok=True)
sys.argv = [sys.argv[0], R1, R3, R4, SEL2, SEL3, SEL5, IDX, OUT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_v4 as a4
import analyze_v3 as a3
from analyze_v3 import load, ck, cell, arrays, run_metrics, summarise, mf1, msd, wilson, holm, runs_at, v2_fold0, v3_sel, CLS, NC, AOM, SEEDS
from analyze_v4 import ttest, paired, ratio_of, compare4, paired_c, split_ratio, youden, pred_dist, aom_within
from scipy import stats
from sklearn.metrics import roc_auc_score

sel2, sel3 = a3.sel2, a3.sel3
sel5 = json.load(open(SEL5)) if os.path.exists(SEL5) else {}
REC = a3.idx["records"]
NORMAL = CLS.index("Normal")
rng = np.random.default_rng(20261212)


# ------------------------------------------------------------------ stage-5 selected cells (fine-tuning variants applied)
def sel5_runs(key):
    s = sel5.get(key)
    if not s:
        return {}, None
    root = R3 if s["dir"].startswith("v3") else R4 if s["dir"].startswith("v4") else R5
    stem = "" if s["name"] == "base" else f"{s['name']}_"
    rs = runs_at(f"{root}/{s['dir']}/{stem}s{{seed}}.json", s["round"])
    v = s["extra"].get("ft_var")
    if v:  # replace the run's own fine-tuned predictions by the selected variant's (untouched/KPJ extras belong to the main fine-tuning)
        out = {}
        for k, (d, c) in rs.items():
            fv = c["ft_var"][v]; c2 = dict(c, val_probs=fv["val_probs"], test_probs=fv["test_probs"])
            ex = {kk: vv for kk, vv in (c.get("extra") or {}).items() if kk.startswith("cross_site") and kk.endswith("_ids")}
            ex.update({kk: vv for kk, vv in fv.items() if kk.startswith("cross_site")})
            c2["extra"] = ex
            out[k] = (d, c2)
        rs = out
    return rs, s


def fixed_runs(sub):
    return runs_at(f"{R5}/{sub}_s{{seed}}.json", 40)


# ------------------------------------------------------------------ B1 selection-clean folds 1-4
def restricted_f1(d, c, excl):
    ids, y, P, site = arrays(d, c); k = np.array([i not in excl for i in ids.tolist()])
    return mf1(y[k], P[k].argmax(1)), int(k.sum()), len(k)


def clean_rest(A, B, m_family=11):
    keys = sorted(set(A) & set(B)); diffs, kept = [], []
    for (seed, f) in keys:
        if f == 0 or (seed, 0) not in A or (seed, 0) not in B:
            continue
        excl = set(A[(seed, 0)][1]["val_ids"]) | set(B[(seed, 0)][1]["val_ids"])
        fa, nk, nt = restricted_f1(*A[(seed, f)], excl); fb, _, _ = restricted_f1(*B[(seed, f)], excl)
        diffs.append(fa - fb); kept.append(nk / nt)
    res = ttest(diffs, ratio_of(A, B), m_family)
    if res:
        res["share_test_kept"] = msd(kept)
    return res


# ------------------------------------------------------------------ B2 per-repeat check
def repeat_t(A, B, metric="f1"):
    keys, diffs = paired(A, B, metric)
    rm = [float(np.mean([d for k, d in zip(keys, diffs) if k[0] == s])) for s in SEEDS if any(k[0] == s for k in keys)]
    if len(rm) < 3:
        return None
    t = stats.ttest_1samp(rm, 0.0)
    h = stats.t.ppf(0.975, len(rm) - 1) * np.std(rm, ddof=1) / math.sqrt(len(rm))
    sd = float(np.std(diffs, ddof=1)); r = ratio_of(A, B)
    return dict(repeat_means=rm, diff=float(np.mean(rm)), ci=[float(np.mean(rm) - h), float(np.mean(rm) + h)], p=float(t.pvalue), df=len(rm) - 1,
                se_floor_corrected=float(math.sqrt(r) * sd), split_sd=sd, ratio=r)


# ------------------------------------------------------------------ B3 operating point
def operating(rs, site=1, reps=5):
    """Validated (Youden) threshold per split; pooled 2x2 counts; Wilson intervals on effective counts (test images
    are each tested once per repeat: counts / reps; untouched images in every split: counts / n_splits)."""
    th, per = [], defaultdict(list)
    agg = defaultdict(Counter)
    Pv = []
    for (seed, f), (d, c) in rs.items():
        yall = np.array(d["labels_all"]); sall = np.array(d["sites_all"])
        vi = np.array(c["val_ids"]); vp = np.array(c["val_probs"]); k = sall[vi] == site
        yv = (yall[vi][k] == AOM).astype(int)
        if yv.sum() in (0, len(yv)):
            continue
        t = youden(vp[k][:, AOM], yv); th.append(float(t))
        ti = np.array(c["test_ids"]); tp_ = np.array(c["test_probs"]); kt = sall[ti] == site; yt = (yall[ti][kt] == AOM).astype(int)
        e = c.get("extra") or {}
        sets = {"site2": (yt, tp_[kt][:, AOM])}
        if "untouched" in e:
            sets["untouched"] = ((yall[np.array(e["untouched_ids"])] == AOM).astype(int), np.array(e["untouched"])[:, AOM])
        Pv.append((t, sets))
    tfix = float(np.median(th)) if th else None
    out = dict(threshold=dict(median=tfix, iqr=[float(np.percentile(th, 25)), float(np.percentile(th, 75))] if th else None,
                              range=[min(th), max(th)] if th else None, n=len(th)))
    for t, sets in Pv:
        for name, (yy, sc) in sets.items():
            for rule, thr in (("validated", t), ("fixed_median", tfix)):
                pp = (sc >= thr).astype(int)
                C = Counter(tp=int(((yy == 1) & (pp == 1)).sum()), fn=int(((yy == 1) & (pp == 0)).sum()),
                            fp=int(((yy == 0) & (pp == 1)).sum()), tn=int(((yy == 0) & (pp == 0)).sum()))
                agg[(name, rule)].update(C)
                per[(name, rule)].append((C["tp"] / max(C["tp"] + C["fn"], 1), C["tn"] / max(C["tn"] + C["fp"], 1)))
    n_splits = len(Pv)
    for (name, rule), C in agg.items():
        div = reps if name == "site2" else n_splits
        se_ = C["tp"] / max(C["tp"] + C["fn"], 1); sp = C["tn"] / max(C["tn"] + C["fp"], 1)
        eff = lambda a, b: wilson(a / div, (a + b) / div)
        sens_l = [a for a, _ in per[(name, rule)]]; spec_l = [b for _, b in per[(name, rule)]]
        res = dict(counts=dict(C), sens=se_, spec=sp, sens_ci=eff(C["tp"], C["fn"]), spec_ci=eff(C["tn"], C["fp"]),
                   ppv_obs=C["tp"] / max(C["tp"] + C["fp"], 1), ppv_obs_ci=eff(C["tp"], C["fp"]),
                   npv_obs=C["tn"] / max(C["tn"] + C["fn"], 1), npv_obs_ci=eff(C["tn"], C["fn"]),
                   prevalence=(C["tp"] + C["fn"]) / max(sum(C.values()), 1),
                   sens_split=dict(median=float(np.median(sens_l)), iqr=[float(np.percentile(sens_l, 25)), float(np.percentile(sens_l, 75))], range=[min(sens_l), max(sens_l)]),
                   spec_split=dict(median=float(np.median(spec_l)), iqr=[float(np.percentile(spec_l, 25)), float(np.percentile(spec_l, 75))], range=[min(spec_l), max(spec_l)]),
                   effective_divisor=div)
        for pi in (0.05, 0.07, 0.20):
            den_p = se_ * pi + (1 - sp) * (1 - pi); den_n = sp * (1 - pi) + (1 - se_) * pi
            res[f"ppv_at_{int(pi*100)}"] = se_ * pi / den_p if den_p > 0 else None
            res[f"npv_at_{int(pi*100)}"] = sp * (1 - pi) / den_n if den_n > 0 else None
            res[f"npv_prevalence_only_{int(pi*100)}"] = 1 - pi
        out[f"{name}/{rule}"] = res
    return out


def untouched_auc(rs):
    au = []
    for d, c in rs.values():
        e = c.get("extra") or {}
        if "untouched" in e:
            y = (np.array(d["labels_all"])[np.array(e["untouched_ids"])] == AOM).astype(int)
            if 0 < y.sum() < len(y):
                au.append(float(roc_auc_score(y, np.array(e["untouched"])[:, AOM])))
    return msd(au)


def npv_normal(rs, site=1):
    """Among images a model calls Normal at Site 2 (and on the untouched cohort): share truly Normal, and share AOM."""
    out = {}
    for where in ("site2", "untouched"):
        n = tn = aom = 0
        for d, c in rs.values():
            if where == "site2":
                ids, y, P, s = arrays(d, c); k = s == site; y, p = y[k], P[k].argmax(1)
            else:
                e = c.get("extra") or {}
                if "untouched" not in e:
                    continue
                y = np.array(d["labels_all"])[np.array(e["untouched_ids"])]; p = np.array(e["untouched"]).argmax(1)
            m = p == NORMAL; n += int(m.sum()); tn += int((y[m] == NORMAL).sum()); aom += int((y[m] == AOM).sum())
        if n:
            out[where] = dict(called_normal=n, truly_normal=tn / n, aom_among_called_normal=aom / n)
    return out


# ------------------------------------------------------------------ B4 / C6 KPJ
def kpj_f1(d, c, key):
    e = c.get("extra") or {}
    if key not in e and not (key.startswith("ref:") and key[4:] in (e.get("kpj_ref") or {})):
        return None
    y = np.array(d["labels_all"])[np.array(e["kpj_test_ids"])]
    P = np.array(e["kpj_ref"][key[4:]]) if key.startswith("ref:") else np.array(e[key])
    return mf1(y, P.argmax(1))


def kpj_series(rs, key):
    return {s: kpj_f1(d, c, key) for (s, f), (d, c) in rs.items() if f == 0 and kpj_f1(d, c, key) is not None}


def kpj_diff(a, b, r):
    ks = sorted(set(a) & set(b))
    if len(ks) < 3:
        return None
    d = np.array([a[k] - b[k] for k in ks]); J = len(d); sd = d.std(ddof=1)
    out = dict(diff=float(d.mean()), n=J, a=msd([a[k] for k in ks]), b=msd([b[k] for k in ks]), a_better=int((d > 0).sum()))
    for nm, rr in (("plain", 0.0), ("corrected", r)):
        se = math.sqrt((1 / J + rr)) * sd if sd > 0 else 1e-12; h = stats.t.ppf(0.975, J - 1) * se
        out[nm] = dict(ci=[float(d.mean() - h), float(d.mean() + h)], p=float(2 * stats.t.sf(abs(d.mean() / se), J - 1)))
    return out


def kpj_chance(rs, adapt):
    """Majority-class and stratified-random references on each seed's KPJ test half; class shares are those of the
    seed's labelled adaptation half (kpj_adapt_n, saved by the stage-5 KPJ runs on the same seed and split)."""
    maj, strat, nad = [], [], []
    for (s, f), (d, c) in rs.items():
        e = c.get("extra") or {}
        if f or "kpj_test_ids" not in e or s not in adapt:
            continue
        y = np.array(d["labels_all"])[np.array(e["kpj_test_ids"])]
        n = np.array(adapt[s], float); pri = n / n.sum(); nad.append(int(n.sum()))
        maj.append(mf1(y, np.full(len(y), int(pri.argmax()))))
        strat.append(float(np.mean([mf1(y, rng.choice(NC, len(y), p=pri)) for _ in range(500)])))
    return dict(majority=msd(maj), stratified_random=msd(strat), n_adapt=nad)


# ------------------------------------------------------------------ B5 untouched with t quantile and r variants
def untouched_t(A, B):
    u = a4.untouched_boot(A, B)
    if not u:
        return None
    keys, diffs = paired(A, B, "f1_untouched"); d = np.array(diffs); J = len(d); r = ratio_of(A, B)
    out = dict(diff=u["diff"], se_test_sampling=u["se_test_sampling"], n_splits=J)
    for nm, rr in (("r0", 0.0), ("r_obs", r)):
        se_tr = math.sqrt((1 / J + rr) * d.var(ddof=1)); se = math.sqrt(se_tr ** 2 + u["se_test_sampling"] ** 2)
        q = stats.t.ppf(0.975, J - 1)
        out[nm] = dict(se_training=se_tr, ci_t=[float(d.mean() - q * se), float(d.mean() + q * se)], p_t=float(2 * stats.t.sf(abs(d.mean() / se), J - 1)))
    return out


# ------------------------------------------------------------------ B7 fold 0 vs folds 1-4 per contrast
def fold_contrast(A, B, metric="f1"):
    keys, diffs = paired(A, B, metric)
    f0 = [x for k, x in zip(keys, diffs) if k[1] == 0]; fr = [x for k, x in zip(keys, diffs) if k[1] != 0]
    if len(f0) < 2 or len(fr) < 2:
        return None
    w = stats.ttest_ind(f0, fr, equal_var=False)
    return dict(fold0=msd(f0), folds1to4=msd(fr), welch_p=float(w.pvalue))


# ------------------------------------------------------------------ B10 relabelling
def relabel_detail(rs):
    L = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts", "turkey956_links.json")))["links"]
    rel2i = {r["rel"]: i for i, r in enumerate(REC) if r["source"] == "turkey"}
    by = defaultdict(list)
    for l in L:
        if l["dev_rel"] in rel2i:
            by[rel2i[l["dev_rel"]]].append(l["label_956"])
    hits = defaultdict(lambda: [0, 0])
    for d, c in rs.values():
        ids, y, P, s = arrays(d, c); p = P.argmax(1)
        for i, yy, pp in zip(ids.tolist(), y.tolist(), p.tolist()):
            if yy == AOM:
                hits[i][0] += int(pp == AOM); hits[i][1] += 1
    tab = defaultdict(Counter); tp = n = 0
    for i, (h, m) in hits.items():
        labs = by.get(i)
        cat = "no linked copy" if not labs else "all AOM" if all(x == "AOM" for x in labs) else "none AOM" if not any(x == "AOM" for x in labs) else "mixed"
        tab[cat]["missed_majority" if h / m < 0.5 else "detected_majority"] += 1
        tab[cat]["n_links"] += len(labs or [])
        if cat == "all AOM":
            tp += h; n += m
    return dict(table={k: dict(v) for k, v in tab.items()}, sens_all_aom_linked=tp / n if n else None, n_aom_images=len(hits),
                n_with_nonaom_copy=sum(1 for i in hits if by.get(i) and any(x != "AOM" for x in by[i])))


# ------------------------------------------------------------------ C3 clipping statistics
def clipstats(sub):
    rows = []
    for s in SEEDS:
        d = load(f"{R5}/{sub}_s{s}.json")
        if d and d["ckpts"][-1].get("clip_stats"):
            rows.append(d["ckpts"][-1]["clip_stats"])
    if not rows:
        return None
    nc = len(rows[0]["n"]); out = dict(clip=rows[0]["clip"], ref=rows[0]["ref"], n_seeds=len(rows), per_class={})
    for i in range(nc):
        n = sum(r["n"][i] for r in rows)
        if n == 0:
            continue
        out["per_class"][CLS[i]] = dict(n=n, mean_norm=sum(r["norm_sum"][i] for r in rows) / n, clipped=sum(r["clipped"][i] for r in rows) / n,
                                        over_ref={str(x): sum(r["over_ref"][j][i] for r in rows) / n for j, x in enumerate(rows[0]["ref"])})
    N = sum(v["n"] for v in out["per_class"].values())
    out["all"] = dict(clipped=sum(v["clipped"] * v["n"] for v in out["per_class"].values()) / N,
                      mean_norm=sum(v["mean_norm"] * v["n"] for v in out["per_class"].values()) / N)
    return out


# ================================================================== main
if __name__ == "__main__":
    A = dict(B1={}, B2={}, B3={}, B4={}, B5={}, B6={}, B7={}, B8={}, B9={}, B10={}, B11={}, C={}, sel5={k: f"{v['dir']}/{v['name']}@{v['round']} {v['extra']}" for k, v in sel5.items()})
    CELLS = {}
    for s in ("S1", "S2", "S3"):
        for m in ("local", "fedavg", "fedbn", "fedper", "fedrep"):
            CELLS[(s, m)] = cell(s, m)
    CEN = a4.central_cell()
    PAIRS = [(sc, a, b) for sc in ("S1", "S2", "S3") for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local"))]
    # ---- B1 / B2 / B7
    clean, rep, f0 = [], [], []
    for sc, a, b in PAIRS:
        n = f"{sc}: {a} - {b}"; CA, CB = CELLS[(sc, a)], CELLS[(sc, b)]
        clean.append((n, clean_rest(CA, CB)))
        rep.append((n, repeat_t(CA, CB)))
        c4 = compare4(CA, CB)
        f0.append((n, c4["fold0"] if c4 else None))
        A["B7"][n] = fold_contrast(CA, CB)
    for a, b in (("fedper", "local"), ("fedbn", "fedavg")):
        n = f"Untouched Site 2: {a} - {b}"; CA, CB = CELLS[("S1", a)], CELLS[("S1", b)]
        c4 = compare4(CA, CB, "f1_untouched")
        clean.append((n, c4["folds1to4"] if c4 else None))  # untouched images were never validation images
        rep.append((n, repeat_t(CA, CB, "f1_untouched")))
        f0.append((n, c4["fold0"] if c4 else None))
        A["B7"][n] = fold_contrast(CA, CB, "f1_untouched")
    for fam, store in ((clean, "folds1to4_clean"), (rep, "per_repeat"), (f0, "fold0_J5")):
        ok = [(n, c) for n, c in fam if c]
        for (n, c), ph in zip(ok, holm([c["p"] for _, c in ok])):
            c["p_holm"] = ph
        A["B1" if store != "per_repeat" else "B2"][store] = dict(ok)
    # ---- B3 / B11 operating points and discrimination
    for m in ("local", "fedavg", "fedbn", "fedper", "fedrep"):
        rs = CELLS[("S1", m)]
        if rs:
            A["B3"][m] = operating(rs)
            A["B11"][m] = dict(untouched_aom_auc=untouched_auc(rs), within_site2_auc=aom_within(rs)["within_site2"], npv_normal=npv_normal(rs),
                               untouched_perclass=a3.untouched_perclass(rs))
    if CEN:
        A["B3"]["central"] = operating(CEN)
        A["B11"]["central"] = dict(untouched_aom_auc=untouched_auc(CEN), within_site2_auc=aom_within(CEN)["within_site2"], npv_normal=npv_normal(CEN),
                                   untouched_perclass=a3.untouched_perclass(CEN))
    # ---- B4 S4 with J=5 correction
    S4 = {m: v2_fold0(f"fenet5/S4/{m}", f"fenet5/S4/{m}") for m in ("local", "fedavg", "fedbn", "fedper")}
    for a, b in (("fedbn", "fedavg"), ("fedper", "local")):
        if S4[a] and S4[b]:
            A["B4"][f"S4: {a} - {b}"] = {met: paired_c(S4[a], S4[b], met) for met in ("f1", "f1_site0", "f1_site1", "f1_site2")}
    # ---- B4 / C6 KPJ after fine-tuning
    F0 = {m: v2_fold0(f"fenet5/S1/{m}", f"fenet5/S1/{m}") for m in ("local", "fedavg", "fedbn", "fedper")}
    F0["central"] = {k: v for k, v in CEN.items() if k[1] == 0}
    r1 = A["B4"]["ratio_S1"] = ratio_of(F0["local"], F0["fedavg"])
    KP = {m: kpj_series(rs, "kpj_ft") for m, rs in F0.items()}
    KA = {m: kpj_series(rs, "kpj_adabn") for m, rs in F0.items()}
    kloc, _ = {}, None
    KJ = fixed_runs("v5/kpj/S1/local/lr0.03_E3")
    if KJ:
        KP["local_chile"] = kpj_series(KJ, "kpj_ft_site0"); KP["local_turkey_v5"] = kpj_series(KJ, "kpj_ft_site1")
        for ref in ("fenet5_E5", "fenet5_E30", "mobilenet_v3_large_E5", "mobilenet_v3_large_E30"):
            KP[f"kpj_only_{ref}"] = kpj_series(KJ, f"ref:{ref}")
        A["B4"]["kpj_adapt_n"] = {s: c["extra"].get("kpj_adapt_n") for (s, f), (d, c) in KJ.items()}
        A["B4"]["kpj_test_n"] = {s: len(c["extra"]["kpj_test_ids"]) for (s, f), (d, c) in KJ.items()}
    A["B4"]["kpj_ft_means"] = {m: msd(list(v.values())) for m, v in KP.items()}
    A["B4"]["kpj_adabn_means"] = {m: msd(list(v.values())) for m, v in KA.items()}
    for m in [k for k in KP if k != "local"]:
        A["B4"][f"kpj_ft {m} - local"] = kpj_diff(KP[m], KP["local"], r1)
    for m in ("fedbn", "fedavg", "fedper"):
        A["B4"][f"kpj_ft {m} - central"] = kpj_diff(KP[m], KP["central"], r1)
        if "local_chile" in KP:
            A["B4"][f"kpj_ft {m} - local_chile"] = kpj_diff(KP[m], KP["local_chile"], r1)
    for m in [k for k in KP if k != "fedbn"]:
        A["B4"][f"kpj_ft fedbn - {m}"] = kpj_diff(KP["fedbn"], KP[m], r1)
    for m in ("fedbn", "fedavg", "fedper", "central"):
        for ref in [k for k in KP if k.startswith("kpj_only_")]:
            A["B4"][f"kpj_ft {m} - {ref}"] = kpj_diff(KP[m], KP[ref], r1)
    A["B11"]["kpj_chance"] = kpj_chance(F0["local"], A["B4"].get("kpj_adapt_n", {}))
    # ---- B5 untouched estimand
    for a, b in (("fedper", "local"), ("fedbn", "fedavg")):
        A["B5"][f"{a} - {b}"] = untouched_t(CELLS[("S1", a)], CELLS[("S1", b)])
    # ---- B6 versions and GPUs of every run used
    vv = Counter()
    for (s, m), rs in list(CELLS.items()) + [(("S1", "central"), CEN)]:
        for (seed, f), (d, c) in rs.items():
            v = d.get("versions") or {}
            vv[(m if m == "central" else "other", "fold0" if f == 0 else "folds1-4", v.get("torch"), v.get("sklearn"), v.get("numpy"), (d.get("resources") or {}).get("gpu"))] += 1
    A["B6"] = [dict(cell=k[0], split=k[1], torch=k[2], sklearn=k[3], numpy=k[4], gpu=k[5], n_runs=n) for k, n in vv.items()]
    # ---- B8 GroupNorm decomposition (fold 0, J=5)
    gnF = v3_sel("S1/fedavg_gn", "grid/S1/fedavg_gn")[0]
    gnL, _ = sel5_runs("gn/S1/local"); gnC, _ = sel5_runs("gn/central")
    pairs8 = {"BN: fedavg - local": (F0["fedavg"], F0["local"]), "GN: fedavg - local": (gnF, gnL),
              "BN: fedavg - central": (F0["fedavg"], F0["central"]), "GN: fedavg - central": (gnF, gnC),
              "central: GN - BN": (gnC, F0["central"]), "local: GN - BN": (gnL, F0["local"]), "fedavg: GN - BN": (gnF, F0["fedavg"])}
    for n, (X, Y) in pairs8.items():
        if X and Y:
            A["B8"][n] = {met: paired_c(X, Y, met) for met in ("f1", "f1_site1", "f1_untouched")}
    # difference in differences: (GN fedavg - GN local) - (BN fedavg - BN local), per seed
    for ref, (gref, bref) in (("local", (gnL, F0["local"])), ("central", (gnC, F0["central"]))):
        ks = sorted(set(gnF) & set(gref) & set(F0["fedavg"]) & set(bref))
        if len(ks) >= 3:
            dd = [(run_metrics(*gnF[k])["f1"] - run_metrics(*gref[k])["f1"]) - (run_metrics(*F0["fedavg"][k])["f1"] - run_metrics(*bref[k])["f1"]) for k in ks]
            se = math.sqrt((1 / len(dd) + r1) * np.var(dd, ddof=1)); q = stats.t.ppf(0.975, len(dd) - 1)
            A["B8"][f"penalty GN - penalty BN (vs {ref})"] = dict(diff=float(np.mean(dd)), ci=[float(np.mean(dd) - q * se), float(np.mean(dd) + q * se)],
                                                                  p=float(2 * stats.t.sf(abs(np.mean(dd) / se), len(dd) - 1)), n=len(dd))
    # ---- B9 matched budget
    e5, _ = sel5_runs("e5r80/S1/fedavg"); fb80 = v3_sel("long/S1/fedbn", "long/S1/fedbn")[0]
    if e5 and fb80:
        A["B9"]["fedbn 80 rounds - fedavg E5 80 rounds"] = {met: paired_c(fb80, e5, met) for met in ("f1", "f1_site0", "f1_site1")}
        A["B9"]["fedbn selected - fedavg E5 80 rounds"] = {met: paired_c(F0["fedbn"], e5, met) for met in ("f1", "f1_site0", "f1_site1")}
    # ---- B10 relabelling
    for m in ("local", "fedbn", "fedper"):
        A["B10"][m] = relabel_detail(CELLS[("S1", m)])
    # ================================================================ C runs
    C = A["C"]
    # C1 pooled + per-site fine-tuning
    cft, s = sel5_runs("centralft")
    if cft:
        C["centralft"] = dict(sel=A["sel5"]["centralft"], cell=summarise(cft)[0], aom_site1=a3.aom_site1(cft))
        for m in ("local", "fedavg", "fedbn", "fedper", "central"):
            R = F0.get(m)
            if R:
                C[f"centralft - {m}"] = {met: paired_c(cft, R, met) for met in ("f1", "f1_site0", "f1_site1", "f1_untouched")}
        fr = v2_fold0("fenet5/S1/fedrep", "fenet5/S1/fedrep")
        if fr:
            C["centralft - fedrep"] = {met: paired_c(cft, fr, met) for met in ("f1", "f1_site0", "f1_site1", "f1_untouched")}
    # C2 / C3 DP
    for m in ("fedavg", "local"):
        nonpriv = v2_fold0(f"dp/{m}/eps0", f"dp/{m}"); eps8 = v2_fold0(f"dp/{m}/eps8", f"dp/{m}")
        for tag in ("C0.1", "C1", "C10", "noclip"):
            rs, s = sel5_runs(f"dp/{m}/{tag}")
            if rs:
                C[f"dp {m} {tag}"] = dict(sel=f"{s['name']}@{s['round']}", cell=a3.dp_cell(rs), pred=pred_dist(rs),
                                          vs_nonprivate=paired_c(rs, nonpriv), vs_nonprivate_site1=paired_c(rs, nonpriv, "f1_site1"))
        rs, s = sel5_runs(f"dpc10/{m}")
        if rs:
            C[f"dpc10 {m}"] = dict(sel=f"{s['name']}@{s['round']}", cell=a3.dp_cell(rs), pred=pred_dist(rs),
                                   vs_nonprivate=paired_c(rs, nonpriv), vs_eps8_C1=paired_c(rs, eps8), vs_eps8_C1_site1=paired_c(rs, eps8, "f1_site1"))
        for tag in ("C0.1_lr0.8", "C1_lr0.8", "C10_lr0.8" if m == "local" else "C10_lr0.2", "noclip_lr0.2" if m == "local" else "noclip_lr0.1", "eps8_lr0.2"):
            C[f"clipstats {m} {tag}"] = clipstats(f"v5/clipstats/{m}/{tag}")
        for tag in ("C0.1", "C1"):
            s = sel5.get(f"dp/{m}/{tag}")
            if s and s["dir"].startswith("v5"):
                C[f"clipstats {m} {tag} selected ({s['name']})"] = clipstats(f"{s['dir']}/{s['name']}")
    # C4 FedAvg + fine-tuning grid, C5 FedAvgM
    for key, label in (("ft/S1", "fedavg_ft"), ("fedavgm/S1", "fedavgm")):
        rs, s = sel5_runs(key)
        if not rs:
            continue
        C[label] = dict(sel=A["sel5"][key], cell=summarise(rs)[0], aom_site1=a3.aom_site1(rs))
        for m, R in F0.items():
            if R and m != "central":
                C[f"{label} - {m}"] = {met: paired_c(rs, R, met) for met in ("f1", "f1_site1")}
        if label == "fedavg_ft":
            Lx = {0: [], 1: []}; aomx = dict(tp=0, n=0)
            for d, c in rs.values():
                ex = c.get("extra") or {}
                for k in (0, 1):
                    if f"cross_site{k}" in ex:
                        ids = np.array(ex[f"cross_site{k}_ids"]); y = np.array(d["labels_all"])[ids]; p = np.array(ex[f"cross_site{k}"]).argmax(1)
                        Lx[k].append(mf1(y, p))
                        if k == 0:
                            mm = y == AOM; aomx["tp"] += int((p[mm] == AOM).sum()); aomx["n"] += int(mm.sum())
            C[label]["cross"] = dict(chile_model_on_turkey_f1=msd(Lx[0]), turkey_model_on_chile_f1=msd(Lx[1]), chile_model_turkish_aom=aomx)
    json.dump(A, open(f"{OUT}/ana_v5.json", "w"), indent=1, default=float)
    # ---- short printout
    print("B1 folds1-4 clean:")
    for n, c in A["B1"]["folds1to4_clean"].items():
        print(f"  {n:34s} d={100*c['diff']:6.1f} [{100*c['ci'][0]:5.1f},{100*c['ci'][1]:5.1f}] p={c['p']:.4f} pHolm={c['p_holm']:.3f} kept={c.get('share_test_kept', [None])[0]}")
    print("B1 fold0 J=5:")
    for n, c in A["B1"]["fold0_J5"].items():
        print(f"  {n:34s} d={100*c['diff']:6.1f} [{100*c['ci'][0]:5.1f},{100*c['ci'][1]:5.1f}] p={c['p']:.4f} pHolm={c['p_holm']:.3f}")
    print("B2 per repeat:")
    for n, c in A["B2"]["per_repeat"].items():
        print(f"  {n:34s} d={100*c['diff']:6.1f} [{100*c['ci'][0]:5.1f},{100*c['ci'][1]:5.1f}] p={c['p']:.4f} pHolm={c['p_holm']:.3f}")
