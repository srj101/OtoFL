"""Round-5 review re-analysis (no training). Writes OUT/ana_r5.json, the DCA figure and r5_* table row files.

T1  Site-2 AOM counts "x/71" (fold 0, five repeats): unique images in the union of the five fold-0 test sets,
    per-image detection, mean per-repeat sensitivity, Wilson intervals (predictions and unique images).
T2  S3 (8 Chilean + 2 Turkish clients): FedPer / FedBN / FedAvg - Local per site, corrected repeated-CV t-test.
T3  Site-conditional test-time correction of FedAvg and centralised S1 models (absent-class masking, per-site prior
    reweighting) over 25 splits; contrasts with the corrected t-test.
T4  Turkish AOM operating point (per-split Youden threshold on Site-2 validation images): PPV/NPV against
    prevalence; decision curves on Site-2 test images (25 splits) and on the untouched cohort.
T5  tab:s-explor recomputed: fold-0 five-seed Nadeau-Bengio corrected t-test for every row; 25-split corrected test
    where 25-split cells exist (Fenet5 S1-S3, centralised, shared classes, untouched; MobileNetV3-L from stage 6).
T6  Untouched cohort per-class sensitivity incl. earwax (25 splits).
T7  MobileNetV3-L fold 0: Site-2 AOM and COM sensitivity per method.
T8  DP learning-rate grid extension (stage 6): reselection over the union grid with the validation-only rule.
T9  MobileNetV3-L over 25 splits (stage 6) analysed like the Fenet5 25-split analysis.

Usage: python analyze_r5.py RESULTS_ROOT PAPER_DIR
  RESULTS_ROOT holds s1..s6/merged/res (the unpacked predictions archives); PAPER_DIR is the manuscript folder.
"""
import sys, os, json, math, glob, re
from collections import defaultdict, Counter
import numpy as np

ROOT, PAPER = sys.argv[1:3]
CODE = os.path.dirname(os.path.abspath(__file__))
R = {i: f"{ROOT}/s{i}/merged/res" for i in range(1, 7)}
ART = f"{CODE}/artifacts"
sys.argv = [sys.argv[0], R[1], R[3], R[4], f"{ART}/selected_v2.json", f"{ART}/selected_v3.json", f"{ART}/selected_v4.json",
            f"{ART}/cache_index_v3.json", ART]
sys.path.insert(0, CODE)
import analyze_v4 as a4
import analyze_v3 as a3
from analyze_v3 import load, ck, arrays, summarise, mf1, msd, wilson, holm, runs_at, v2_fold0, v3_sel, CLS, NC, AOM, SEEDS
from analyze_v4 import ttest, compare4, paired_c, ratio_of, youden, split_ratio
from scipy import stats

COM = CLS.index("COM"); EAR = CLS.index("Earwax")
sel2, sel3 = a3.sel2, a3.sel3
sel5 = json.load(open(f"{ART}/selected_v5.json"))

# memoise run metrics (compare4 / paired_c recompute them for every contrast)
_rm = a3.run_metrics; _mc = {}
def run_metrics(d, c):
    k = id(c)
    if k not in _mc:
        _mc[k] = (c, _rm(d, c))
    return _mc[k][1]
a3.run_metrics = run_metrics; a4.run_metrics = run_metrics


def selruns(s):
    """Runs of a stage-4/5 selection entry (fine-tuning variant applied, as in analyze_v5.sel5_runs)."""
    root = R[3] if s["dir"].startswith("v3") else R[4] if s["dir"].startswith("v4") else R[5]
    stem = "" if s["name"] == "base" else f"{s['name']}_"
    rs = runs_at(f"{root}/{s['dir']}/{stem}s{{seed}}.json", s["round"])
    v = (s.get("extra") or {}).get("ft_var")
    if v:
        out = {}
        for k, (d, c) in rs.items():
            fv = c["ft_var"][v]; c2 = dict(c, val_probs=fv["val_probs"], test_probs=fv["test_probs"])
            ex = {kk: vv for kk, vv in (c.get("extra") or {}).items() if kk.startswith("cross_site") and kk.endswith("_ids")}
            ex.update({kk: vv for kk, vv in fv.items() if kk.startswith("cross_site")})
            c2["extra"] = ex; out[k] = (d, c2)
        rs = out
    return rs


def r1(x):
    return None if x is None else round(100 * x, 1)


# ================================================================== T1: AOM "x/71"
def aom_count(rs, src="test", site=1, cls=AOM):
    hits = defaultdict(lambda: [0, 0]); per = []
    for (seed, f), (d, c) in sorted(rs.items()):
        yall = np.array(d["labels_all"])
        if src == "test":
            ids, y, P, s = arrays(d, c); k = (s == site) & (y == cls); img = ids[k]; hit = P.argmax(1)[k] == cls
        else:
            e = c.get("extra") or {}
            if "cross_site0" not in e:
                continue
            ids = np.array(e["cross_site0_ids"]); y = yall[ids]; k = y == cls; img = ids[k]; hit = np.array(e["cross_site0"]).argmax(1)[k] == cls
        per.append(dict(seed=seed, tp=int(hit.sum()), n=int(len(hit))))
        for i, h in zip(img.tolist(), hit.tolist()):
            hits[i][0] += int(h); hits[i][1] += 1
    if not per:
        return None
    tp = sum(p["tp"] for p in per); n = sum(p["n"] for p in per); nu = len(hits)
    rep = [p["tp"] / p["n"] for p in per if p["n"]]
    ms = float(np.mean(rep))
    return dict(tp=tp, n_pred=n, n_unique_images=nu, tested_times=dict(Counter(v[1] for v in hits.values())),
                images_detected_at_least_once=sum(v[0] > 0 for v in hits.values()),
                images_detected_majority=sum(v[0] / v[1] > 0.5 for v in hits.values()),
                per_repeat=per, mean_repeat_sens=ms, repeat_sens_range=[min(rep), max(rep)],
                pooled_sens=tp / n, wilson_predictions=wilson(tp, n), wilson_unique=wilson(round(ms * nu), nu))


def t1():
    C = {}
    for m in ("central", "local", "fedavg", "fedbn", "fedper", "ditto", "fedrep"):
        key = "fenet5/central" if m == "central" else f"fenet5/S1/{m}"
        C[f"Fenet5 S1 {m} (tab:site2class, tab:errors)"] = aom_count(v2_fold0(key, key))
    for m in ("local", "fedavg", "fedbn", "fedper", "fedper_head", "fedrep", "ditto"):
        s = sel2[f"fenet5/S1/{m}"]
        C[f"cross {m} (tab:cross)"] = aom_count(runs_at(f"{R[3]}/v3/cross/S1/{m}/s{{seed}}.json", s["round"]), src="cross")
    C["cross fedavg+FT (tab:cross)"] = aom_count(selruns(sel5["ft/S1"]), src="cross")
    for m in ("local", "fedavg"):
        for e in ("eps0", "eps2", "eps4", "eps8"):
            C[f"dp {m} {e} (tab:dp)"] = aom_count(v2_fold0(f"dp/{m}/{e}", f"dp/{m}"))
        C[f"dp {m} clip-only (tab:dp)"] = aom_count(v3_sel(f"dp/{m}/clip", f"dp/{m}")[0])
    for e in ("eps2", "eps4", "eps8"):
        C[f"dp fedavg_own {e} (tab:dp)"] = aom_count(v3_sel(f"dp/fedavg_own/{e}", "dp/fedavg_own")[0])
    for m in ("local", "fedavg"):
        for tag in ("C0.1", "C1", "C10", "noclip"):
            C[f"dpclip {m} {tag} (tab:s-dpclip)"] = aom_count(selruns(sel5[f"dp/{m}/{tag}"]))
        C[f"dpc10 {m} eps8 (tab:s-dpclip)"] = aom_count(selruns(sel5[f"dpc10/{m}"]))
    for k in ("e5r80/S1/fedavg", "fedavgm/S1", "ft/S1", "centralft", "gn/S1/local", "gn/central"):
        C[f"s1extra {k} (tab:s-s1extra)"] = aom_count(selruns(sel5[k]))
    for m in ("local", "fedavg", "central"):
        C[f"dino {m} (tab:foldzero)"] = aom_count(v3_sel(f"dino/{m}", f"grid/dino/{m}")[0])
    return C


def wording(c):
    if not c:
        return None
    w = c["wilson_predictions"]; u = c["wilson_unique"]
    return (f"AOM sensitivity {100*c['pooled_sens']:.0f}% ({c['tp']}/{c['n_pred']} test predictions over five repeats, "
            f"{c['n_unique_images']} unique images; Wilson 95% CI {100*w[0]:.0f}-{100*w[1]:.0f}%)")


# ================================================================== cells
CELLS = {}
for s in ("S1", "S2", "S3"):
    for m in ("local", "fedavg", "fedbn", "fedper", "fedrep"):
        CELLS[(s, m)] = a3.cell(s, m)
for m in ("local", "fedavg", "fedbn", "fedper"):
    CELLS[("shared", m)] = a3.cell("shared", m)
CEN = a4.central_cell()


# ================================================================== T2: S3 per-site
def t2():
    out = {"client_sites": None}
    d0 = next(iter(CELLS[("S3", "local")].values()))[0]
    out["client_sites"] = d0["client_site"]
    fam = []
    for m in ("fedper", "fedbn", "fedavg"):
        for met in ("f1", "f1_site0", "f1_site1", "f1_sitebal"):
            r = compare4(CELLS[("S3", m)], CELLS[("S3", "local")], met)
            out[f"{m} - local {met}"] = r
            if met in ("f1_site0", "f1_site1"):
                fam.append((f"{m} - local {met}", r))
    for (n, c), ph in zip(fam, holm([c["p"] for _, c in fam])):
        c["p_holm_within_6_site_contrasts"] = ph
    # cell means per site
    for m in ("local", "fedavg", "fedbn", "fedper"):
        S, _ = summarise(CELLS[("S3", m)])
        out[f"cell {m}"] = {k: S["mean_sd"].get(k) for k in ("f1", "f1_site0", "f1_site1", "f1_sitebal")}
    # share of the pooled test set from each site
    n0 = [int((arrays(d, c)[3] == 0).sum()) for d, c in CELLS[("S3", "local")].values()]
    n1 = [int((arrays(d, c)[3] == 1).sum()) for d, c in CELLS[("S3", "local")].values()]
    out["test_images_per_split"] = dict(site0=msd(n0), site1=msd(n1))
    return out


# ================================================================== T3: site-conditional correction
def site_counts(d):
    cs = defaultdict(lambda: np.zeros(NC))
    for s, cc in zip(d["client_site"], d["client_classes"]):
        cs[s] += np.array(cc, float)
    return cs


def correct_cell(rs, mode, ref=None):
    out = {}
    for key, (d, c) in rs.items():
        if d["client_site"][0] == -1:  # centralised: per-site training counts from the S1 run of the same split
            if ref is None or key not in ref:
                continue
            cs = site_counts(ref[key][0])
            g = np.array(d["client_classes"][0], float)
            if not np.allclose(cs[0] + cs[1], g):
                continue
        else:
            cs = site_counts(d); g = cs[0] + cs[1]
        pg = g / g.sum()
        W = {}
        for s in (0, 1):
            ps = cs[s] / cs[s].sum()
            W[s] = (cs[s] > 0).astype(float) if mode == "mask" else np.where(pg > 0, ps / np.maximum(pg, 1e-12), 0.0)
        ids = np.array(c["test_ids"]); site = np.array(d["sites_all"])[ids]; P = np.array(c["test_probs"])
        Q = P * np.stack([W[s] for s in site]); Q = Q / Q.sum(1, keepdims=True)
        c2 = dict(c, test_probs=Q.tolist())
        e = c.get("extra") or {}
        if "untouched" in e:
            U = np.array(e["untouched"]) * W[1]; c2["extra"] = dict(e, untouched=(U / U.sum(1, keepdims=True)).tolist())
        out[key] = (d, c2)
    return out


def t3():
    out = {}
    MET = ("f1", "f1_site0", "f1_site1", "f1_sitebal", "f1_untouched")
    base = {"fedavg": CELLS[("S1", "fedavg")], "central": CEN}
    ref = CELLS[("S1", "fedavg")]
    V = {}
    for m, rs in base.items():
        V[f"{m}"] = rs
        V[f"{m}+mask"] = correct_cell(rs, "mask", ref)
        V[f"{m}+prior"] = correct_cell(rs, "prior", ref)
    for k, rs in V.items():
        S, _ = summarise(rs)
        out[f"cell {k}"] = dict(n=S["n"], **{met: S["mean_sd"].get(met) for met in MET})
        pc = a3.perclass_site(rs, 1)
        out[f"cell {k}"]["site2_AOM_sens"] = pc.get("AOM", {}).get("sens")
        for b in ("local", "fedbn", "fedper"):
            out[f"{k} - {b}"] = {met: compare4(rs, CELLS[("S1", b)], met) for met in MET}
        if k != "fedavg" and k.startswith("fedavg"):
            out[f"{k} - fedavg"] = {met: compare4(rs, base["fedavg"], met) for met in MET}
        if k != "central" and k.startswith("central"):
            out[f"{k} - central"] = {met: compare4(rs, base["central"], met) for met in MET}
    for b in ("local", "fedbn", "fedper"):
        S, _ = summarise(CELLS[("S1", b)])
        out[f"cell {b}"] = dict(n=S["n"], **{met: S["mean_sd"].get(met) for met in MET})
    return out


# ================================================================== T4: operating point, PPV/NPV vs prevalence, DCA
def t4_scores(rs, site=1):
    S = dict(site2=[], untouched=[]); TH = []
    for key, (d, c) in rs.items():
        yall = np.array(d["labels_all"]); sall = np.array(d["sites_all"])
        vi = np.array(c["val_ids"]); vp = np.array(c["val_probs"]); k = sall[vi] == site
        yv = (yall[vi][k] == AOM).astype(int)
        t = youden(vp[k][:, AOM], yv) if 0 < yv.sum() < len(yv) else None
        ti = np.array(c["test_ids"]); kt = sall[ti] == site
        S["site2"].append(((yall[ti][kt] == AOM).astype(int), np.array(c["test_probs"])[kt][:, AOM], t))
        e = c.get("extra") or {}
        if "untouched" in e:
            S["untouched"].append(((yall[np.array(e["untouched_ids"])] == AOM).astype(int), np.array(e["untouched"])[:, AOM], t))
        TH.append(t)
    return S, TH


def ppv_npv(se, sp, pi):
    a = se * pi + (1 - sp) * (1 - pi); b = sp * (1 - pi) + (1 - se) * pi
    return (se * pi / a if a > 0 else None), (sp * (1 - pi) / b if b > 0 else None)


def t4(rsd, figpath):
    out = {}; curves = {}
    PT = np.round(np.arange(0.05, 0.501, 0.01), 2)
    for m, rs in rsd.items():
        S, TH = t4_scores(rs)
        th = [t for t in TH if t is not None]
        res = dict(threshold=dict(median=float(np.median(th)), iqr=[float(np.percentile(th, 25)), float(np.percentile(th, 75))], n=len(th)))
        for name, L in S.items():
            if not L:
                continue
            Cn = Counter()
            for y, sc, t in L:
                if t is None:
                    continue
                p = sc >= t
                Cn.update(tp=int((p & (y == 1)).sum()), fn=int((~p & (y == 1)).sum()), fp=int((p & (y == 0)).sum()), tn=int((~p & (y == 0)).sum()))
            div = 5 if name == "site2" else len(L)
            se = Cn["tp"] / (Cn["tp"] + Cn["fn"]); sp = Cn["tn"] / (Cn["tn"] + Cn["fp"])
            sci = wilson(Cn["tp"] / div, (Cn["tp"] + Cn["fn"]) / div); pci = wilson(Cn["tn"] / div, (Cn["tn"] + Cn["fp"]) / div)
            r = dict(counts=dict(Cn), sens=se, spec=sp, sens_ci=sci, spec_ci=pci, effective_divisor=div,
                     prevalence=(Cn["tp"] + Cn["fn"]) / sum(Cn.values()), by_prevalence={})
            for pi in (0.05, 0.07, 0.10, 0.20, 0.30, 0.50):
                pv, nv = ppv_npv(se, sp, pi); lo = ppv_npv(sci[0], pci[0], pi); hi = ppv_npv(sci[1], pci[1], pi)
                r["by_prevalence"][f"{pi:.2f}"] = dict(ppv=pv, ppv_ci=[lo[0], hi[0]], npv=nv, npv_ci=[lo[1], hi[1]])
            # decision curve on the AOM probability, pooled over splits
            y = np.concatenate([a for a, _, _ in L]); sc = np.concatenate([b for _, b, _ in L]); n = len(y); prev = y.mean()
            nb = []; nb_all = []
            for pt in PT:
                p = sc >= pt; w = pt / (1 - pt)
                nb.append(float(((p & (y == 1)).sum() - w * (p & (y == 0)).sum()) / n)); nb_all.append(float(prev - w * (1 - prev)))
            # validated-threshold policy (one point per split, pooled)
            r["net_benefit_validated_policy_at_median_threshold"] = None
            r["dca"] = dict(pt=PT.tolist(), nb=nb, treat_all=nb_all, n_predictions=int(n), prevalence=float(prev))
            curves.setdefault(name, {})[m] = r["dca"]
            res[name] = r
        out[m] = res
    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"local": "#0072B2", "fedper": "#009E73", "fedbn": "#E69F00", "fedavg": "#D55E00", "central": "#CC79A7"}
    lab = {"local": "Local (Turkish model)", "fedper": "FedPer", "fedbn": "FedBN", "fedavg": "FedAvg", "central": "Centralised"}
    ls = {"local": "-", "fedper": "--", "fedbn": "-.", "fedavg": ":", "central": (0, (5, 1, 1, 1))}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, (name, title) in zip(axs, (("site2", "Site 2 test images (25 splits)"), ("untouched", "Untouched Turkish cohort (25 models)"))):
        any_ = next(iter(curves[name].values()))
        ax.plot(any_["pt"], any_["treat_all"], color="0.45", lw=1.2, label="Treat all")
        ax.axhline(0, color="0.2", lw=0.9, label="Treat none")
        for m, c in curves[name].items():
            ax.plot(c["pt"], c["nb"], color=cols[m], ls=ls[m], lw=1.6, label=lab[m])
        top = max(max(c["nb"]) for c in curves[name].values())
        ax.set_ylim(-0.02, top * 1.25 + 0.01); ax.set_xlim(0.05, 0.5)
        ax.set_xlabel("Threshold probability for AOM"); ax.set_ylabel("Net benefit")
        ax.set_title(f"{title}; AOM prevalence {100*any_['prevalence']:.1f}%", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
    axs[1].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(figpath); plt.close(fig)
    return out


# ================================================================== T5: tab:s-explor recomputed
def t5():
    RS = {}
    def rk(key):
        if key not in RS:
            sub = f"dp/{key.split('/')[1]}" if key.startswith("dp/") else key
            RS[key] = v2_fold0(key, sub) if key in sel2 else {}
        return RS[key]
    def s2(name, ref):
        return runs_at(f"{R[2]}/v2s2/{name}_s{{seed}}.json", sel2[ref]["round"]) if ref in sel2 else {}
    MN = {}  # stage-6 MobileNetV3-L 25-split cells
    for sc in ("S1", "S3"):
        for m in ("local", "fedavg", "fedbn", "fedper"):
            MN[(sc, m)] = mn_cell(f"{sc}/{m}", f"mnv3/{sc}/{m}")
    MN["central"] = mn_cell("central", "mnv3/central")
    rows = []
    def ex(name, A, B, metric="f1", cv=None):
        r = paired_c(A, B, metric) if A and B else None
        cvr = None
        if cv:
            CA, CB = cv
            if CA and CB and len(CA) >= 20 and len(CB) >= 20:
                cvr = compare4(CA, CB, metric)
        rows.append(dict(name=name, metric=metric, fold0=r, cv25=cvr))
    methods = ["local", "fedprox", "scaffold", "scaffold_m", "fedbn", "otofl", "fedper", "fedper_head", "fedrep", "ditto", "fedla"]
    def cvc(sc, m):
        if m == "central":
            return CEN
        c = CELLS.get((sc, m))
        return c if c and len(c) >= 20 else None
    def mnc(sc, m):
        return MN["central"] if m == "central" else MN.get((sc, m))
    for sc in ("S1", "S2", "S3"):
        for m in methods:
            ex(f"fenet5 {sc}: {m} - fedavg", rk(f"fenet5/{sc}/{m}"), rk(f"fenet5/{sc}/fedavg"), cv=(cvc(sc, m), cvc(sc, "fedavg")))
        for m in ("fedbn", "fedper", "ditto", "fedrep", "fedper_head", "otofl"):
            ex(f"fenet5 {sc}: {m} - local", rk(f"fenet5/{sc}/{m}"), rk(f"fenet5/{sc}/local"), cv=(cvc(sc, m), cvc(sc, "local")))
        ex(f"fenet5 {sc}: otofl - fedbn", rk(f"fenet5/{sc}/otofl"), rk(f"fenet5/{sc}/fedbn"))
        ex(f"fenet5 {sc}: fedper - fedper_head", rk(f"fenet5/{sc}/fedper"), rk(f"fenet5/{sc}/fedper_head"))
        ex(f"fenet5 {sc}: central - fedper", rk("fenet5/central"), rk(f"fenet5/{sc}/fedper"), cv=(CEN, cvc(sc, "fedper")))
        ex(f"fenet5 {sc}: central - local", rk("fenet5/central"), rk(f"fenet5/{sc}/local"), cv=(CEN, cvc(sc, "local")))
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local"), ("fedavg", "local")):
            ex(f"mnv3 {sc}: {a} - {b}", rk(f"mnv3/{sc}/{a}"), rk(f"mnv3/{sc}/{b}"), cv=(mnc(sc, a), mnc(sc, b)))
        ex(f"mnv3 {sc}: central - fedper", rk("mnv3/central"), rk(f"mnv3/{sc}/fedper"), cv=(MN["central"], mnc(sc, "fedper")))
        for m in ("local", "fedavg", "fedbn", "fedper"):
            ex(f"{sc} {m}: mnv3 - fenet5", rk(f"mnv3/{sc}/{m}"), rk(f"fenet5/{sc}/{m}"), cv=(mnc(sc, m), cvc(sc, m)))
        for s in (0, 1):
            for a, b in (("fedbn", "fedavg"), ("fedper", "local"), ("fedper", "fedbn")):
                ex(f"fenet5 {sc} site{s}: {a} - {b}", rk(f"fenet5/{sc}/{a}"), rk(f"fenet5/{sc}/{b}"), f"f1_site{s}", cv=(cvc(sc, a), cvc(sc, b)))
    for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local"), ("fedavg", "local")):
        ex(f"S4: {a} - {b}", rk(f"fenet5/S4/{a}"), rk(f"fenet5/S4/{b}"))
        for s in (0, 1, 2):
            ex(f"S4 site{s}: {a} - {b}", rk(f"fenet5/S4/{a}"), rk(f"fenet5/S4/{b}"), f"f1_site{s}")
    ex("S4: central - fedper", rk("fenet5/S4central"), rk("fenet5/S4/fedper"))
    for m in ("local", "fedbn", "fedper", "otofl", "ditto", "fedrep"):
        ex(f"Untouched: {m} - fedavg", rk(f"fenet5/S1/{m}"), rk("fenet5/S1/fedavg"), "f1_untouched", cv=(cvc("S1", m), cvc("S1", "fedavg")))
    ex("Untouched: central - fedper", rk("fenet5/central"), rk("fenet5/S1/fedper"), "f1_untouched", cv=(CEN, cvc("S1", "fedper")))
    ex("Untouched: central - local", rk("fenet5/central"), rk("fenet5/S1/local"), "f1_untouched", cv=(CEN, cvc("S1", "local")))
    for e in (0, 2, 4, 8):
        ex(f"DP eps{e}: fedavg - local", rk(f"dp/fedavg/eps{e}"), rk(f"dp/local/eps{e}"))
        for s in (0, 1):
            ex(f"DP eps{e} site{s}: fedavg - local", rk(f"dp/fedavg/eps{e}"), rk(f"dp/local/eps{e}"), f"f1_site{s}")
    S2 = {}
    for a in ("0.1", "1.0"):
        for m in ("local", "fedavg", "fedbn", "fedper", "ditto"):
            S2[f"alpha{a}/{m}"] = s2(f"alpha{a}/{m}", f"fenet5/S2/{m}")
    for m in ("local", "fedavg", "fedbn", "fedper"):
        S2[f"shared/{m}"] = s2(f"shared/{m}", f"fenet5/S1/{m}")
    S2["shared/central"] = s2("shared/central", "fenet5/central")
    for fl in ("gray", "mask", "g_0.967", "g_0.93"):
        S2[f"{fl}/central"] = s2(f"{fl}/central", "fenet5/central")
        for m in (("local", "fedbn", "fedper") if fl in ("gray", "mask") else ("local", "fedavg", "fedbn", "fedper")):
            S2[f"{fl}/{m}"] = s2(f"{fl}/{m}", f"fenet5/S1/{m}")
    for a in ("0.1", "1.0"):
        for m in ("fedbn", "fedper", "ditto"):
            ex(f"Stage 2: alpha{a}: {m} - fedavg", S2[f"alpha{a}/{m}"], S2[f"alpha{a}/fedavg"])
            ex(f"Stage 2: alpha{a}: {m} - local", S2[f"alpha{a}/{m}"], S2[f"alpha{a}/local"])
    for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local"), ("central", "fedper"), ("central", "local")):
        cv = (CEN if a == "central" else CELLS[("shared", a)], CELLS[("shared", b)]) if a != "central" else None
        ex(f"Stage 2: shared: {a} - {b}", S2[f"shared/{a}"], S2[f"shared/{b}"], cv=cv)
    for fl in ("gray", "mask"):
        for m in ("central", "local", "fedbn", "fedper"):
            ref = "fenet5/central" if m == "central" else f"fenet5/S1/{m}"
            ex(f"Stage 2: {fl}: colour - {fl} ({m})", rk(ref), S2[f"{fl}/{m}"])
        ex(f"Stage 2: {fl}: fedper - local", S2[f"{fl}/fedper"], S2[f"{fl}/local"])
    for g in ("g_0.967", "g_0.93"):
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local")):
            ex(f"Stage 2: {g}: {a} - {b}", S2[f"{g}/{a}"], S2[f"{g}/{b}"])
    return [r for r in rows if r["fold0"]]


NAME = dict(central="Centralised", local="Local", fedavg="FedAvg", fedprox="FedProx", scaffold="SCAFFOLD", scaffold_m="SCAFFOLD-m",
            fedbn="FedBN", otofl="AP-FedBN", fedper_head="FedPer-head", fedper="FedPer", fedrep="FedRep", ditto="Ditto", fedla="FedLA",
            colour="colour", gray="greyscale", mask="masked")


def pretty(n):
    n = n.replace("fenet5 ", "Fenet5, ").replace("mnv3 - fenet5", "MNV3-L $-$ Fenet5").replace("mnv3 ", "MNV3-L, ")
    n = re.sub(r"site(\d)", lambda m: f"Site~{int(m.group(1))+1}", n)
    n = n.replace("Stage 2: ", "").replace("alpha0.1", "S2, $\\alpha=0.1$").replace("alpha1.0", "S2, $\\alpha=1.0$")
    n = n.replace("shared:", "Shared classes:").replace("g_0.967", "$\\tau=0.967$").replace("g_0.93", "$\\tau=0.93$")
    n = re.sub(r"DP eps(\d)", lambda m: "DP, non-private" if m.group(1) == "0" else f"DP, $\\varepsilon={m.group(1)}$", n)
    n = n.replace("gray:", "Greyscale:").replace("mask:", "Masked:").replace("(gray)", "")
    toks = re.split(r"(\W+)", n)
    n = "".join(NAME.get(t, t) if t not in ("colour", "gray", "mask") else t for t in toks)
    n = n.replace("colour - gray", "colour $-$ greyscale").replace("colour - mask", "colour $-$ masked")
    return n.replace(" - ", " $-$ ").replace("_", "\\_")


def pv(p):
    return "--" if p is None else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def iv(v):
    return f"[{100*v[0]:+.1f}, {100*v[1]:+.1f}]"


# ================================================================== T6 / T7
def t6():
    out = {}
    for m in ("local", "fedavg", "fedbn", "silobn", "fedavg_adabn", "fedavg_gn", "fedper", "fedrep"):
        rs = CELLS.get(("S1", m)) or a3.cell("S1", m)
        out[m] = a3.untouched_perclass(rs).get("Earwax")
    out["central"] = a3.untouched_perclass(CEN).get("Earwax")
    return out


def t7():
    out = {}
    for m in ("local", "fedavg", "fedbn", "fedper", "central"):
        key = "mnv3/central" if m == "central" else f"mnv3/S1/{m}"
        rs = v2_fold0(key, key)
        out[m] = dict(AOM=aom_count(rs, cls=AOM), COM=aom_count(rs, cls=COM), Normal=aom_count(rs, cls=CLS.index("Normal")),
                      Earwax=aom_count(rs, cls=EAR), n_seeds=len(rs))
    return out


# ================================================================== T8: DP grid extension
def dp_select():
    """Union grid (v2 lr 0.05-0.2 / v3 fedavg_own lr 0.05-0.2 / v6 lr 0.4-3.2); rule of select_v2.py."""
    from sklearn.metrics import f1_score
    files = defaultdict(list)
    for m in ("local", "fedavg"):
        files[m] += glob.glob(f"{R[1]}/v2/dp/{m}/eps*_lr*_s*.json") + glob.glob(f"{R[6]}/v6/dp/{m}/eps*_lr*_s*.json")
    files["fedavg_own"] += glob.glob(f"{R[3]}/v3/dp/fedavg_own/eps*_lr*_s*.json") + glob.glob(f"{R[6]}/v6/dp/fedavg_own/eps*_lr*_s*.json")
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(dict))); path = {}
    for m, L in files.items():
        for f in L:
            mm = re.match(r"eps(\d+)_lr([\d.]+)_s(\d+)\.json", os.path.basename(f)); e, lr, seed = mm.group(1), float(mm.group(2)), int(mm.group(3))
            d = load(f); a = d["args"]; key = f"{m}/eps{e}"; cfg = (a["local_epochs"], a["lr"])
            path[(key, cfg, seed)] = f; y = np.array(d["labels_all"])
            for c in d["ckpts"]:
                if c["val_ids"]:
                    vi = np.array(c["val_ids"]); p = np.array(c["val_probs"]).argmax(1)
                    scores[key][cfg][seed][c["round"]] = f1_score(y[vi], p, average="macro", labels=np.unique(y[vi]))
    sel = {}; log = {}
    for key, cfgs in scores.items():
        best = None; ns = max(len(v) for v in cfgs.values()); log[key] = {}
        for cfg, seeds in cfgs.items():
            for rd in sorted(set.intersection(*[set(v) for v in seeds.values()])):
                vals = [seeds[s][rd] for s in seeds]; mean = float(np.mean(vals))
                log[key][f"lr{cfg[1]:g}@{rd}"] = round(mean, 5)
                if len(vals) < ns:
                    continue
                o = (-round(mean, 6), cfg[0], rd, cfg[1])
                if best is None or o < best[0]:
                    best = (o, cfg, rd, mean)
        _, cfg, rd, mean = best
        rs = {}
        for seed in SEEDS:
            d = load(path[(key, cfg, seed)]); rs[(seed, 0)] = (d, ck(d, rd))
        sel[key] = dict(lr=cfg[1], round=rd, val_f1=mean, at_new_edge=cfg[1] == 3.2, runs=rs,
                        best_old_grid=max((v, k) for k, v in log[key].items() if float(k[2:].split("@")[0]) <= 0.2))
    return sel, log


def t8():
    sel, log = dp_select()
    out = {"selection": {}, "log": log}
    for k, s in sel.items():
        cellv = a3.dp_cell(s["runs"])
        out["selection"][k] = dict(lr=s["lr"], round=s["round"], val_f1=s["val_f1"], at_new_edge=s["at_new_edge"],
                                   best_old_grid=s["best_old_grid"], cell=cellv, aom=aom_count(s["runs"]),
                                   old_selection=(sel2.get(f"dp/{k}") or sel3.get(f"dp/{k}") or {}).get("name"))
    L0 = sel["local/eps0"]["runs"]; F0 = sel["fedavg/eps0"]["runs"]
    C = {}
    for e in ("2", "4", "8"):
        loc, fa, own = sel[f"local/eps{e}"]["runs"], sel[f"fedavg/eps{e}"]["runs"], sel[f"fedavg_own/eps{e}"]["runs"]
        for nm, rs in (("local", loc), ("fedavg", fa), ("fedavg_own", own)):
            C[f"eps{e} {nm} - nonprivate local"] = {met: paired_c(rs, L0, met) for met in ("f1", "f1_site1")}
            C[f"eps{e} {nm} - nonprivate same method"] = paired_c(rs, L0 if nm == "local" else F0)
        C[f"eps{e} fedavg(common) - local"] = {met: paired_c(fa, loc, met) for met in ("f1", "f1_site0", "f1_site1")}
        C[f"eps{e} fedavg(common) - fedavg_own"] = {met: paired_c(fa, own, met) for met in ("f1", "f1_site1")}
        C[f"eps{e} fedavg_own - local"] = {met: paired_c(own, loc, met) for met in ("f1", "f1_site1")}
    C["nonprivate fedavg - local"] = {met: paired_c(F0, L0, met) for met in ("f1", "f1_site1")}
    out["contrasts"] = C
    out["clip_only_C1_sel5"] = {m: dict(sel=sel5[f"dp/{m}/C1"]["name"], cell=a3.dp_cell(selruns(sel5[f"dp/{m}/C1"])),
                                        aom=aom_count(selruns(sel5[f"dp/{m}/C1"]))) for m in ("local", "fedavg")}
    return out


def pm(x, d=1):
    return "--" if not x or x[0] is None else f"{100*x[0]:.{d}f} $\\pm$ {100*x[1]:.{d}f}"


def dprow(eps, name, d, lr):
    sig = "--" if not d.get("sigma_per_client") else " / ".join(f"{x:.2f}" for x in d["sigma_per_client"])
    if d.get("sigma_per_client") and all(x == 0 for x in d["sigma_per_client"]):
        sig = "0 / 0"
    es = "--" if not d.get("eps_spent_per_client") else " / ".join(f"{x:.2f}" for x in d["eps_spent_per_client"])
    a = d["aom_site1"]
    return (f"{eps} & {name} & {lr} & {sig} & {es} & {pm(d['f1'])} & {pm(d['f1_site0'])} & {pm(d['f1_site1'])} & "
            f"{a['tp']}/{a['n']} ({100*a['sens']:.0f}) \\\\")


# ================================================================== T9: MobileNetV3-L, 25 splits
def mn_cell(arm, selkey):
    rnd = sel2[selkey]["round"]; out = {}
    for seed in SEEDS:
        for f in range(5):
            d = load(f"{R[6]}/v6/mnv3cv/{arm}/s{seed}_f{f}.json")
            if d is not None:
                out[(seed, f)] = (d, ck(d, rnd))
    return out


def kpj_series(rs, key):
    out = {}
    for k, (d, c) in rs.items():
        e = c.get("extra") or {}
        if key in e:
            out[k] = mf1(np.array(d["labels_all"])[np.array(e["kpj_test_ids"])], np.array(e[key]).argmax(1))
    return out


def t9():
    M = {}
    for sc in ("S1", "S3"):
        for m in ("local", "fedavg", "fedbn", "fedper"):
            M[(sc, m)] = mn_cell(f"{sc}/{m}", f"mnv3/{sc}/{m}")
    M[("S1", "central")] = mn_cell("central", "mnv3/central")
    out = dict(n_runs={f"{a}/{b}": len(v) for (a, b), v in M.items()}, cells={}, ratio={})
    for (sc, m), rs in M.items():
        S, _ = summarise(rs)
        out["cells"][f"{sc}/{m}"] = {k: S["mean_sd"].get(k) for k in ("f1", "f1_site0", "f1_site1", "f1_sitebal", "f1_untouched", "bacc")}
        out["ratio"][f"{sc}/{m}"] = float(np.mean([split_ratio(d) for d, _ in rs.values()]))
    conf = []
    for sc in ("S1", "S3"):
        for a, b in (("fedbn", "fedavg"), ("fedper", "fedbn"), ("fedper", "local")):
            conf.append((f"{sc}: {a} - {b}", compare4(M[(sc, a)], M[(sc, b)], m_family=8)))
    for a, b in (("fedper", "local"), ("fedbn", "fedavg")):
        conf.append((f"Untouched Site 2: {a} - {b}", compare4(M[("S1", a)], M[("S1", b)], "f1_untouched", m_family=8)))
    out["family_holm8"] = a4.family4(conf)
    ex = {}
    for sc in ("S1", "S3"):
        for a, b in (("fedavg", "local"), ("fedbn", "local"), ("fedper", "local"), ("fedbn", "fedavg"), ("fedper", "fedbn")):
            for met in ("f1", "f1_site0", "f1_site1", "f1_sitebal"):
                ex[f"{sc}: {a} - {b} [{met}]"] = compare4(M[(sc, a)], M[(sc, b)], met)
    for b in ("local", "fedavg", "fedbn", "fedper"):
        for met in ("f1", "f1_site0", "f1_site1", "f1_sitebal", "f1_untouched"):
            ex[f"S1: central - {b} [{met}]"] = compare4(M[("S1", "central")], M[("S1", b)], met)
    for m in ("local", "fedavg", "fedbn", "fedper"):
        ex[f"S1: fedper - local [f1_untouched]"] = compare4(M[("S1", "fedper")], M[("S1", "local")], "f1_untouched")
    out["exploratory"] = ex
    # Fenet5 vs MNV3 (same splits)
    out["mnv3_minus_fenet5"] = {f"{sc}/{m}": compare4(M[(sc, m)], CELLS[(sc, m)]) for sc in ("S1", "S3") for m in ("local", "fedavg", "fedbn", "fedper")}
    out["mnv3_minus_fenet5"]["central"] = compare4(M[("S1", "central")], CEN)
    out["perclass_site2"] = {}
    for k, rs in M.items():
        if k[0] == "S1":
            pc = a3.perclass_site(rs, 1)
            out["perclass_site2"][k[1]] = {c: pc.get(c) for c in ("AOM", "COM", "Normal", "Earwax")}
            out["perclass_site2"][k[1]]["untouched"] = a3.untouched_perclass(rs)
    out["perclass_site2_S3"] = {k[1]: {c: a3.perclass_site(rs, 1).get(c) for c in ("AOM", "COM")} for k, rs in M.items() if k[0] == "S3"}
    # KPJ (third hospital), all 25 splits (test half fixed)
    kp = {}
    for m in ("local", "fedavg", "fedbn", "fedper", "central"):
        rs = M[("S1", m)]
        kp[m] = {key: msd(list(kpj_series(rs, key).values())) for key in ("kpj_site0", "kpj_site1", "kpj_adabn", "kpj_ft")}
    r = out["ratio"]["S1/local"]
    for m in ("fedavg", "fedbn", "fedper", "central"):
        for key in ("kpj_site0", "kpj_site1", "kpj_adabn", "kpj_ft"):
            A_, B_ = kpj_series(M[("S1", m)], key), kpj_series(M[("S1", "local")], key)
            ks = sorted(set(A_) & set(B_))
            if len(ks) >= 3:
                kp[f"{m} - local {key}"] = ttest([A_[k] - B_[k] for k in ks], r)
    out["kpj"] = kp
    return out, M


# ================================================================== main
if __name__ == "__main__":
    A = {}
    print("T1"); A["T1_aom71"] = t1()
    A["T1_wording"] = {k: wording(v) for k, v in A["T1_aom71"].items()}
    print("T2"); A["T2_S3_per_site"] = t2()
    print("T3"); A["T3_site_conditional"] = t3()
    print("T4")
    os.makedirs(f"{PAPER}/figures", exist_ok=True)
    A["T4_aom_utility"] = t4({"local": CELLS[("S1", "local")], "fedper": CELLS[("S1", "fedper")], "fedbn": CELLS[("S1", "fedbn")],
                              "fedavg": CELLS[("S1", "fedavg")], "central": CEN}, f"{PAPER}/figures/dca_aom_r5.pdf")
    print("T6"); A["T6_untouched_earwax"] = t6()
    rows = [f"{NAME.get(m, {'silobn': 'SiloBN', 'fedavg_adabn': 'FedAvg+AdaBN', 'fedavg_gn': 'FedAvg+GN'}.get(m, m))} & "
            f"{100*v['sens']:.0f} [{max(0, 100*v['sens_wilson'][0]):.0f}--{100*v['sens_wilson'][1]:.0f}] \\\\"
            for m, v in A["T6_untouched_earwax"].items() if v]
    open(f"{PAPER}/tables/r5_untouched_earwax_row.tex", "w").write(
        "% Untouched cohort, Earwax column for tab:perclass (115 images; sensitivity %, Wilson 95% interval over the 115 images;\n"
        "% mean over the 25 split models). Source: analyze_r5.py T6 (artifacts/ana_r5.json T6_untouched_earwax).\n" + "\n".join(rows) + "\n")
    print("T7"); A["T7_mnv3_fold0_perclass"] = t7()
    print("T8"); A["T8_dp_grid"] = t8()
    D = A["T8_dp_grid"]["selection"]
    lr = lambda k: f"{D[k]['lr']:g}"
    rows = [dprow("--", "Local, non-private", D["local/eps0"]["cell"], lr("local/eps0")),
            dprow("--", "FedAvg, non-private", D["fedavg/eps0"]["cell"], lr("fedavg/eps0"))]
    CO = A["T8_dp_grid"]["clip_only_C1_sel5"]
    for m, nm in (("local", "Local"), ("fedavg", "FedAvg")):
        rows.append(dprow("--", f"{nm}, clipping only", CO[m]["cell"], CO[m]["sel"].split("lr")[1]))
    for e in ("2", "4", "8"):
        rows.append("\\addlinespace[2pt]")
        rows.append(dprow(e, "DP-Local", D[f"local/eps{e}"]["cell"], lr(f"local/eps{e}")))
        rows.append(dprow(e, "DP-FedAvg, common $\\sigma$", D[f"fedavg/eps{e}"]["cell"], lr(f"fedavg/eps{e}")))
        rows.append(dprow(e, "DP-FedAvg, own $\\sigma$", D[f"fedavg_own/eps{e}"]["cell"], lr(f"fedavg_own/eps{e}")))
    open(f"{PAPER}/tables/r5_dp_rows.tex", "w").write(
        "% tab:dp rows after the stage-6 learning-rate extension (union grid lr 0.05-3.2; validation-only selection as select_v2.py).\n"
        "% Clipping-only rows: C=1 arm of the stage-5 grid (lr up to 12.8, selected_v5.json). Source: analyze_r5.py T8.\n" + "\n".join(rows) + "\n")
    print("T9"); A["T9_mnv3cv"], M = t9()
    C9 = A["T9_mnv3cv"]["cells"]
    def cvrow(lab, k1, k3):
        a, b = C9.get(k1), C9.get(k3) if k3 else None
        s1 = f"{pm(a['f1'])} & {100*a['f1_sitebal'][0]:.1f} & {100*a['f1_site1'][0]:.1f}"
        s3 = f"{pm(b['f1'])} & {100*b['f1_sitebal'][0]:.1f} & {100*b['f1_site1'][0]:.1f}" if b else "\\multicolumn{3}{c}{\\emph{same model as in S1}}"
        return f"{lab} & {s1} & \\multicolumn{{3}}{{c}}{{\\emph{{not run}}}} & {s3} \\\\"
    rows = [cvrow("Local", "S1/local", "S3/local"), "\\addlinespace[2pt]", cvrow("FedAvg", "S1/fedavg", "S3/fedavg"),
            cvrow("FedBN", "S1/fedbn", "S3/fedbn"), "\\addlinespace[2pt]", cvrow("FedPer", "S1/fedper", "S3/fedper"),
            "\\addlinespace[2pt]", cvrow("Centralised", "S1/central", None)]
    open(f"{PAPER}/tables/r5_mnv3cv_rows.tex", "w").write(
        "% tab:cv-format rows for ImageNet-pre-trained MobileNetV3-L (fully fine-tuned, lr 0.01, E=3, fold-0 validation-selected checkpoint)\n"
        "% over 25 split-runs (stage 6, v6/mnv3cv). Pooled mean +- SD, site-balanced and Site 2 macro-F1 (means). S2 not run.\n"
        "% Source: analyze_r5.py T9 (artifacts/ana_r5.json T9_mnv3cv).\n" + "\n".join(rows) + "\n")
    print("T5"); X = t5(); A["T5_explor"] = X
    rows = []
    for r in X:
        f0 = r["fold0"]; cv = r["cv25"]
        cvs = f"{100*cv['diff']:+.1f} {iv(cv['ci'])}, {pv(cv['p'])}" if cv else "--"
        rows.append(f"{pretty(r['name'])} & {100*f0['diff']:+.1f} & {iv(f0['ci'])} & {f0['a_better']}/{f0['n']} & {pv(f0['p'])} & {cvs} \\\\")
    open(f"{PAPER}/tables/r5_explor_rows.tex", "w").write(
        "% Replacement rows for tab:s-explor (fold-0 exploratory comparisons). Columns: comparison; Delta (macro-F1 points, fold 0,\n"
        "% five repeats); 95% CI and p from the Nadeau-Bengio corrected t-test over the five overlapping fold-0 splits (J=5, 4 df,\n"
        "% r = mean n_test/n_train); wins; last column: the same contrast over 25 split-runs (corrected repeated-CV t-test,\n"
        "% Delta [95% CI], p) where 25-split runs exist. All p unadjusted. Source: analyze_r5.py T5.\n" + "\n".join(rows) + "\n")
    json.dump(A, open(f"{ART}/ana_r5.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print("done")
