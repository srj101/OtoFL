"""Turn ana_v4.json into the LaTeX table rows of the round-3 additions. No number is typed by hand.

Usage: python tables_v4.py ANA_V4_JSON PAPER_DIR [ANA_V3_JSON]      Writes PAPER_DIR/tables/v4_*.tex
(ANA_V3_JSON, the released stage-3 analysis with the protocol ratio 0.25, adds that column to the statistics table.)
"""
import sys, os, json

A = json.load(open(sys.argv[1])); P = sys.argv[2]
A3 = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
T = os.path.join(P, "tables"); os.makedirs(T, exist_ok=True)
NAME = dict(local="Local", fedavg="FedAvg", fedbn="FedBN", fedper="FedPer", fedrep="FedRep", central="Centralised")


def write(name, rows):
    open(os.path.join(T, name), "w").write("\n".join(rows) + "\n")


def p1(x):
    return "--" if x is None else f"{100*x:.0f}"


def pm(x):
    return "--" if not x or x[0] is None else f"{100*x[0]:.1f} $\\pm$ {100*x[1]:.1f}"


def d1(c):
    return "--" if not c else f"{100*c['diff']:+.1f} [{100*c['ci'][0]:+.1f}, {100*c['ci'][1]:+.1f}]"


def pv(p):
    return "--" if p is None else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


# ------------------------------------------------ AOM at Site 2 over 25 splits: default and validated threshold
rows = []
for m in ("local", "fedavg", "fedbn", "fedper", "fedrep", "central"):
    t = A["threshold"].get(m); a = A["aom"].get(m)
    if not t:
        continue
    n = t["default"]["n_runs"]
    mark = "$^{a}$" if n != 25 else ""
    dv, vv, uv = t["default"], t["validated"], t.get("untouched_validated", {})
    rows.append(f"{NAME[m]}{mark} & {a['within_site2'][0]*100:.0f} & {p1(dv['sens'])} & {p1(dv['spec'])} & {p1(vv['sens'])} & {p1(vv['spec'])} & "
                f"{p1(vv['ppv_at_7'])} & {p1(vv['npv_at_7'])} & {p1(uv.get('sens'))} & {p1(uv.get('spec'))} & {p1(uv.get('ppv_observed'))} & {p1(uv.get('npv_observed'))} \\\\")
write("v4_aom_rows.tex", rows)

# ------------------------------------------------ centralised over 25 splits (row for tab:cv) and headroom rows (tab:conf)
C = A.get("central", {})
if C.get("cell"):
    ms = C["cell"]["mean_sd"]; mark = "$^{b}$" if C["n_splits"] != 25 else ""
    write("v4_cv_central_row.tex", ["\\addlinespace[2pt]",
          f"Centralised{mark} & {pm(ms.get('f1'))} & {100*ms['f1_sitebal'][0]:.1f} & {100*ms['f1_site1'][0]:.1f} & \\multicolumn{{6}}{{c}}{{\\emph{{same model as in S1}}}} \\\\"])
    rows = ["\\midrule", "\\multicolumn{9}{l}{\\emph{Headroom: centralised training against the S1 methods (exploratory, outside the Holm family)}} \\\\"]
    for m in ("local", "fedper", "fedbn"):
        c = C.get(f"central - {m} f1"); sb = C.get(f"central - {m} f1_sitebal")
        if c:
            rows.append(f"S1 & Centralised $-$ {NAME[m]} & {100*c['diff']:+.1f} & [{100*c['ci'][0]:+.1f}, {100*c['ci'][1]:+.1f}] & {c['a_better']}/{c['n_splits']} & "
                        f"{pv(c['p'])} & -- & {100*c['mde80']:.1f} & {d1(sb)} \\\\")
    write("v4_conf_headroom_rows.tex", rows)
else:
    write("v4_cv_central_row.tex", ["% centralised 25-split runs not yet available"])
    write("v4_conf_headroom_rows.tex", ["% centralised 25-split runs not yet available"])

# ------------------------------------------------ S4 per class (supplement)
rows = []
for m in ("local", "fedavg", "fedbn", "fedper", "central"):
    s = A["s4"].get(m)
    if not s:
        continue
    cells = []
    for site in ("turkey", "kpj"):
        for c in ("AOM", "COM"):
            x = s[site].get(c)
            cells.append("--" if not x else f"{100*x['sens']:.0f} ({100*x['ci'][0]:.0f}--{100*x['ci'][1]:.0f})")
    rows.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
write("v4_s4class_rows.tex", rows)

# ------------------------------------------------ predicted classes at Site 2 under DP (supplement)
CL = ["Normal", "Earwax", "AOM", "COM", "Myringosclerosis"]
rows = []
for k, v in A["dp_pred"].items():
    m, rest = k.split(" ", 1)
    lab = {"eps0": "non-private", "eps2": "$\\varepsilon=2$", "eps8": "$\\varepsilon=8$", "clip-only (v3)": "clipping only"}.get(rest, rest)
    rows.append(f"{NAME[m]} & {lab} & " + " & ".join(f"{100*v['pred_share'].get(c, 0):.0f}" for c in CL) + " \\\\")
for k, v in A.get("v4", {}).items():
    if k.startswith("dp ") and v and v.get("pred"):
        _, m, tag = k.split(" ")
        lab = {"C0.1": "clipping only, $C=0.1$", "C1": "clipping only, $C=1$", "C10": "clipping only, $C=10$", "noclip": "no clipping, no noise"}[tag]
        rows.append(f"{NAME[m]} & {lab} & " + " & ".join(f"{100*v['pred'].get('pred_share', {}).get(c, 0):.0f}" for c in CL) + " \\\\")
one = next(iter(A["dp_pred"].values()))
rows.append("\\midrule")
rows.append("\\multicolumn{2}{l}{Reference labels} & " + " & ".join(f"{100*one['true_share_one_run'].get(c, 0):.0f}" for c in CL) + " \\\\")
write("v4_dppred_rows.tex", rows)

# ------------------------------------------------ DP clipping controls (supplement / main text)
rows = []
for m in ("local", "fedavg"):
    for tag in ("C0.1", "C1", "C10", "noclip"):
        v = A.get("v4", {}).get(f"dp {m} {tag}")
        if not v:
            continue
        cl = v["cell"]; a = cl["aom_site1"]
        lab = {"C0.1": "$C=0.1$", "C1": "$C=1$", "C10": "$C=10$", "noclip": "no clipping"}[tag]
        rows.append(f"{NAME[m]} & {lab} & {v['sel'].split('@')[0].replace('_', ' ')} & {pm(cl['f1'])} & {pm(cl['f1_site1'])} & {a['tp']}/{a['n']} & {d1(v['vs_nonprivate'])} \\\\")
write("v4_dpclip_rows.tex", rows or ["% no stage-4 DP runs"])

# ------------------------------------------------ stage-4 S1 additions (fold 0)
rows = []
V = A.get("v4", {})
LAB = dict(fedavg_ft="FedAvg + local fine-tuning", fedavgm="FedAvgM (server momentum 0.9)", fedavg_e5r80="FedAvg, $E=5$, 80 rounds",
           gn_local="Local, group norm", gn_central="Centralised, group norm")
for k in ("fedavg_e5r80", "fedavgm", "fedavg_ft", "gn_local", "gn_central"):
    v = V.get(k)
    if not v:
        continue
    ms = v["cell"]["mean_sd"]; a = v["aom_site1"]
    vs = V.get(f"{k} - local", {}).get("f1") if k != "gn_central" else None
    vb = V.get(f"{k} - fedbn", {}).get("f1") if k != "gn_central" else None
    rows.append(f"{LAB[k]} & {v['sel'].replace('_', ' ')} & {pm(ms.get('f1'))} & {pm(ms.get('f1_site1'))} & {pm(ms.get('f1_untouched'))} & {a['tp']}/{a['n']} & {d1(vs)} & {d1(vb)} \\\\")
write("v4_s1extra_rows.tex", rows or ["% no stage-4 runs"])
# ------------------------------------------------ confirmatory family: protocol ratio, observed ratio, folds 1-4 only
LAB = {"fedbn - fedavg": "FedBN $-$ FedAvg", "fedper - fedbn": "FedPer $-$ FedBN", "fedper - local": "FedPer $-$ Local"}
rows = []
for k, c in A["confirmatory"].items():
    sc, comp = k.split(": ")
    old = A3.get("confirmatory", {}).get(k, {})
    f = c["folds1to4"]
    sc_ = "Untouched" if sc.startswith("Untouched") else sc
    rows.append(f"{sc_} & {LAB[comp]} & {pv(old.get('p_holm'))} & {d1(c)} & {pv(c['p_holm'])} & {100*c['mde80']:.1f} / {100*c['mde80_holm1']:.1f} & "
                f"{d1(f)} & {pv(f['p_holm'])} \\\\")
write("v4_stats_rows.tex", rows)
# ------------------------------------------------ fold 0 against folds 1-4 (mean pooled macro-F1)
rows = []
NM = dict(NAME, silobn="SiloBN", fedavg_adabn="FedAvg+AdaBN", fedavg_gn="FedAvg+GN")
for m in ("local", "fedavg", "fedbn", "fedper", "fedrep", "silobn", "fedavg_adabn", "fedavg_gn"):
    cells = []
    for sc in ("S1", "S2", "S3"):
        v = A["fold0_vs_rest"].get(f"{sc}/{m}")
        cells += ["--", "--"] if not v else [f"{100*v['fold0'][0]:.1f}", f"{100*v['folds1to4'][0]:.1f}"]
    rows.append(f"{NM[m]} & " + " & ".join(cells) + " \\\\")
write("v4_fold0rest_rows.tex", rows)
# ------------------------------------------------ Site 2 and site-balanced differences for the controls, shared classes, pre-trained
CLN = {"silobn - fedavg": "SiloBN $-$ FedAvg", "fedbn - silobn": "FedBN $-$ SiloBN", "fedavg_gn - fedavg": "FedAvg+GN $-$ FedAvg",
       "fedbn - fedavg_gn": "FedBN $-$ FedAvg+GN", "fedavg_adabn - fedavg": "FedAvg+AdaBN $-$ FedAvg", "fedbn - fedavg_adabn": "FedBN $-$ FedAvg+AdaBN"}
rows = []; prev = None
for k, v in A["controls_site"].items():
    sc, comp = k.split(": ")
    if prev and sc != prev:
        rows.append("\\addlinespace[2pt]")
    prev = sc
    rows.append(f"{sc} & {CLN[comp]} & {d1(v['f1_site1'])} & {d1(v['f1_sitebal'])} \\\\")
rows.append("\\midrule")
for k, v in A["shared_site"].items():
    rows.append(f"Shared classes & {LAB.get(k, k)} & {d1(v['f1_site1'])} & {d1(v['f1_sitebal'])} \\\\")
for k, v in A["pretrained"].items():
    comp = k.split(": ")[1]
    rows.append(f"MobileNetV3-L$^{{a}}$ & {LAB.get(comp, comp.replace(' - ', ' $-$ ').replace('fedavg', 'FedAvg').replace('local', 'Local'))} & {d1(v['f1_site1'])} & {d1(v['f1_sitebal'])} \\\\")
write("v4_ctrlsite_rows.tex", rows)
print("written v4 tables")
