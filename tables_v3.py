"""Turn ana_v3.json into the LaTeX table rows of the stage-3 (v3) analysis. No number is typed by hand.

Usage: python tables_v3.py ANA_V3_JSON SELECTED_V2 SELECTED_V3 PAPER_DIR
Writes PAPER_DIR/tables/v3_*.tex
"""
import sys, os, json

A = json.load(open(sys.argv[1])); S2 = json.load(open(sys.argv[2])); S3 = json.load(open(sys.argv[3])); P = sys.argv[4]
T = os.path.join(P, "tables"); os.makedirs(T, exist_ok=True)
C = A["cells"]
NAME = dict(local="Local", fedavg="FedAvg", fedbn="FedBN", silobn="SiloBN", fedavg_adabn="FedAvg+AdaBN", fedavg_gn="FedAvg+GN",
            fedper="FedPer", fedrep="FedRep", fedper_head="FedPer-head", ditto="Ditto", fedrs="FedRS", central="Centralised")
SC = ("S1", "S2", "S3")


def write(name, rows):
    open(os.path.join(T, name), "w").write("\n".join(rows) + "\n")


def pm(x, d=1):
    return "--" if not x or x[0] is None else f"{100*x[0]:.{d}f} $\\pm$ {100*x[1]:.{d}f}"


def m1(x, d=1):
    return "--" if not x or x[0] is None else f"{100*x[0]:.{d}f}"


def iv(v):
    return f"[{100*v[0]:+.1f}, {100*v[1]:+.1f}]"


def pv(p):
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.995 else "1.000")


def cell(k, metric):
    c = C.get(k)
    return c["mean_sd"].get(metric) if c else None


def pct(x):
    return 0.0 if abs(x) < 1e-9 else 100 * x


# ------------------------------------------------ 25-split main table (S1-S3)
rows = []
for m in ("local", "fedavg", "fedbn", "silobn", "fedavg_adabn", "fedavg_gn", "fedper", "fedrep"):
    cells = []
    for sc in SC:
        k = f"{sc}/{m}"
        if k not in C:
            cells += ["--"] * 3; continue
        mark = "$^{a}$" if C[k]["n"] != 25 else ""
        cells += [pm(cell(k, "f1")) + mark, m1(cell(k, "f1_sitebal")), m1(cell(k, "f1_site1"))]
    rows.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    if m in ("local", "fedavg_gn"):
        rows.append("\\addlinespace[2pt]")
write("v3_cv_rows.tex", rows)

# ------------------------------------------------ calibration and discrimination (supplement)
rows = []
for sc in SC:
    for m in ("local", "fedavg", "fedbn", "silobn", "fedavg_adabn", "fedavg_gn", "fedper", "fedrep"):
        k = f"{sc}/{m}"
        if k not in C:
            continue
        aucs = [cell(k, f"auc_{c}") for c in ("Normal", "Earwax", "AOM", "COM", "Myringosclerosis")]
        mark = "$^{a}$" if C[k]["n"] != 25 else ""
        rows.append(f"{sc} & {NAME[m]}{mark} & {pm(cell(k, 'bacc'))} & " + " & ".join(m1(a) for a in aucs)
                    + f" & {m1(cell(k, 'brier'))} & {m1(cell(k, 'ece'))} \\\\")
    rows.append("\\addlinespace[2pt]")
write("v3_calib_rows.tex", rows[:-1])


# ------------------------------------------------ confirmatory family (corrected repeated-CV t, Holm over 11)
def crow(label, c, holm=True, sb=None):
    s = (f"{label} & {100*c['diff']:+.1f} & {iv(c['ci'])} & {c['a_better']}/{c['n_splits']} & {pv(c['p'])} & "
         f"{pv(c.get('p_holm')) if holm else '--'} & {100*c['mde80']:.1f}")
    s += f" & {100*sb['diff']:+.1f} {iv(sb['ci'])}" if sb else " & --"
    return s + " \\\\"


LAB = {"fedbn - fedavg": "FedBN $-$ FedAvg", "fedper - fedbn": "FedPer $-$ FedBN", "fedper - local": "FedPer $-$ Local"}
rows = []
for k, c in A["confirmatory"].items():
    sc, comp = k.split(": ")
    sb = A["confirmatory_sitebal"].get(k)
    rows.append(crow(f"{sc} & {LAB[comp]}", c, sb=sb))
    if k.startswith("S3: fedper - local"):
        rows.append("\\addlinespace[2pt]")
rows.append("\\midrule")
rows.append("\\multicolumn{9}{l}{\\emph{S2 and S3 scored on each site's whole test set (common test distribution; outside the Holm family)}} \\\\")
for k, c in A["confirmatory_S2_common"].items():
    sc, comp = k.split(": ")
    rows.append(crow(f"{sc}, common & {LAB[comp]}", c, holm=False))
write("v3_conf_rows.tex", rows)

# ------------------------------------------------ control family (Holm within)
CL = {"silobn - fedavg": "SiloBN $-$ FedAvg", "fedbn - silobn": "FedBN $-$ SiloBN", "fedavg_gn - fedavg": "FedAvg+GN $-$ FedAvg",
      "fedbn - fedavg_gn": "FedBN $-$ FedAvg+GN", "fedavg_adabn - fedavg": "FedAvg+AdaBN $-$ FedAvg",
      "fedbn - fedavg_adabn": "FedBN $-$ FedAvg+AdaBN"}
rows = []
prev = None
for k, c in A["controls"].items():
    sc, comp = k.split(": ")
    if prev and sc != prev:
        rows.append("\\addlinespace[2pt]")
    prev = sc
    rows.append(f"{sc} & {CL[comp]} & {100*c['diff']:+.1f} & {iv(c['ci'])} & {c['a_better']}/{c['n_splits']} & {pv(c['p'])} & {pv(c['p_holm'])} \\\\")
write("v3_controls_rows.tex", rows)

# ------------------------------------------------ shared-class task (25 splits)
rows = []
for m in ("local", "fedavg", "fedbn", "fedper"):
    k = f"shared/{m}"
    rows.append(f"{NAME[m]} & {pm(cell(k, 'f1'))} & {pm(cell(k, 'f1_site0'))} & {pm(cell(k, 'f1_site1'))} & {pm(cell(k, 'f1_sitebal'))} \\\\")
rows.append("\\midrule")
for k, c in A["shared"].items():
    comp = k.split(": ")[1]
    nm = {"fedbn - fedavg": "FedBN $-$ FedAvg", "fedper - local": "FedPer $-$ Local", "fedper - fedbn": "FedPer $-$ FedBN",
          "fedavg - local": "FedAvg $-$ Local"}[comp]
    rows.append(f"{nm} & \\multicolumn{{4}}{{l}}{{{100*c['diff']:+.1f} {iv(c['ci'])}; wins {c['a_better']}/{c['n_splits']}; "
                f"$p_{{\\text{{Holm}}}}={pv(c['p_holm'])}$}} \\\\")
write("v3_shared_rows.tex", rows)


# ------------------------------------------------ per-class sensitivity at Site 2 and on the untouched cohort (S1, 25 splits)
def sens(x):
    if x is None or x.get("sens") is None:
        return "--"
    w = x["sens_wilson"]
    return f"{100*x['sens']:.0f} [{pct(w[0]):.0f}--{pct(w[1]):.0f}]"


rows = []
for m in ("local", "fedavg", "fedbn", "silobn", "fedavg_adabn", "fedavg_gn", "fedper", "fedrep"):
    pc = A["perclass"].get(f"S1/{m}", {}).get("site1", {}); up = A["untouched_perclass"].get(f"S1/{m}", {})
    rows.append(f"{NAME[m]} & {sens(pc.get('AOM'))} & {sens(pc.get('Normal'))} & {sens(pc.get('Earwax'))} & {sens(pc.get('COM'))} & "
                f"{sens(up.get('AOM'))} & {sens(up.get('Normal'))} & {sens(up.get('Myringosclerosis'))} \\\\")
write("v3_perclass_rows.tex", rows)

# untouched cohort macro-F1 (25 splits)
rows = []
for m in ("local", "fedavg", "fedbn", "silobn", "fedavg_adabn", "fedavg_gn", "fedper", "fedrep"):
    rows.append(f"{NAME[m]} & {pm(cell(f'S1/{m}', 'f1_untouched'))} \\\\")
write("v3_untouched_rows.tex", rows)


# ------------------------------------------------ DP (all arms)
def lr_of(key, sel):
    s = sel.get(key)
    return f"{s['lr']:g}" if s and "lr" in s else "--"


def dprow(eps, name, d, lr):
    sig = "--" if not d.get("sigma_per_client") else " / ".join(f"{x:.2f}" for x in d["sigma_per_client"])
    if d.get("sigma_per_client") and all(x == 0 for x in d["sigma_per_client"]):
        sig = "0 / 0"
    es = "--" if not d.get("eps_spent_per_client") else " / ".join(f"{x:.2f}" for x in d["eps_spent_per_client"])
    a = d["aom_site1"]
    return (f"{eps} & {name} & {lr} & {sig} & {es} & {pm(d['f1'])} & {pm(d['f1_site0'])} & {pm(d['f1_site1'])} & "
            f"{a['tp']}/{a['n']} ({100*a['sens']:.0f}) \\\\")


D = A["dp"]; rows = []
rows.append(dprow("--", "Local, non-private", D["v2 local eps0"], lr_of("dp/local/eps0", S2)))
rows.append(dprow("--", "FedAvg, non-private", D["v2 fedavg eps0"], lr_of("dp/fedavg/eps0", S2)))
rows.append(dprow("--", "Local, clipping only", D["local clip-only"], lr_of("dp/local/clip", S3)))
rows.append(dprow("--", "FedAvg, clipping only", D["fedavg clip-only"], lr_of("dp/fedavg/clip", S3)))
for e in ("2", "4", "8"):
    rows.append("\\addlinespace[2pt]")
    rows.append(dprow(e, "DP-Local", D[f"v2 local eps{e}"], lr_of(f"dp/local/eps{e}", S2)))
    rows.append(dprow(e, "DP-FedAvg, common $\\sigma$", D[f"v2 fedavg eps{e}"], lr_of(f"dp/fedavg/eps{e}", S2)))
    rows.append(dprow(e, "DP-FedAvg, own $\\sigma$", D[f"fedavg_own eps{e}"], lr_of(f"dp/fedavg_own/eps{e}", S3)))
write("v3_dp_rows.tex", rows)

# ------------------------------------------------ cross-site recognition (S1, fold 0)
CN = dict(local="Local", fedavg="FedAvg", fedbn="FedBN", fedper="FedPer", fedper_head="FedPer-head", fedrep="FedRep", ditto="Ditto")
rows = []
for m, c in A["cross"].items():
    a = c["chile_model_turkish_aom"]
    rows.append(f"{CN[m]} & {pm(c['chile_model_on_turkey_f1'])} & {a['tp']}/{a['n']} & {pm(c['turkey_model_on_chile_f1'])} \\\\")
write("v3_cross_rows.tex", rows)

# ------------------------------------------------ fold-0 additions: FedRS and frozen DINOv2
F0 = A["fold0"]; rows = []
for sc in SC:
    c = F0[f"{sc}: fedrs - fedavg"]; b = F0[f"{sc}: fedbn - fedrs"]
    rows.append(f"{sc} & FedRS & {pm(c['a'])} & FedRS $-$ FedAvg {100*c['diff']:+.1f} {iv(c['ci'])}, {c['a_better']}/{c['n']}; "
                f"FedBN $-$ FedRS {100*b['diff']:+.1f} {iv(b['ci'])}, {b['a_better']}/{b['n']} \\\\")
rows.append("\\addlinespace[2pt]")
for m in ("local", "fedavg", "central"):
    d = F0[f"dino {m}"]["mean_sd"]; a = F0[f"dino {m} aom_site1"]
    rows.append(f"S1 & DINOv2, {NAME[m]} & {pm(d['f1'])} & Site~1 {m1(d['f1_site0'])}; Site~2 {m1(d['f1_site1'])}; untouched "
                f"{m1(d['f1_untouched'])}; Site~2 AOM {a['tp']}/{a['n']} \\\\")
EN0 = dict(fedavg="FedAvg", fedbn="FedBN", fedper="FedPer", fedrep="FedRep", local="Local")
for k, c in A["exploratory"].items():   # five-split exploratory comparisons (S2 FedRep was run on fold 0 only)
    if c["n_splits"] == 25:
        continue
    sc, comp = k.split(": "); a_, b_ = comp.split(" - ")
    rows.append("\\addlinespace[2pt]")
    rows.append(f"{sc} & {EN0[a_]} & {pm(A['cells'][f'{sc}/{a_}']['mean_sd']['f1'])} & {EN0[a_]} $-$ {EN0[b_]} {100*c['diff']:+.1f} {iv(c['ci'])}, {c['a_better']}/{c['n_splits']} \\\\")
write("v3_fold0_rows.tex", rows)

# ------------------------------------------------ 80 rounds and grid edge (supplement)
rows = []
for k, v in A["long"].items():
    c = v["cmp_vs_40"]
    rows.append(f"{k.replace('/', ' & ').replace('fedavg', 'FedAvg').replace('fedbn', 'FedBN').replace('fedprox', 'FedProx')} & {v['round']} & "
                f"{pm(c['a'])} & {pm(c['b'])} & {100*c['diff']:+.1f} {iv(c['ci'])} & {c['a_better']}/{c['n']} \\\\")
write("v3_long_rows.tex", rows)
rows = []
for k, v in A["edge"].items():
    sc, m = k.split("/")
    c = v.get("cmp")
    rows.append(f"{sc} & {NAME[m]} & {v['v2'].replace('_', ', ')} & {v['reselected'].replace('_', ', ')} & "
                f"{'yes' if v['changed'] else 'no'} & {(f'{100*c[chr(100)+chr(105)+chr(102)+chr(102)]:+.1f} ' + iv(c['ci'])) if c else '--'} \\\\")
write("v3_edge_rows.tex", rows)

# ------------------------------------------------ hospital identification after the shortcut controls
rows = []
for k, lab in (("gray", "Hospital identity, CNN, grey-scale images"), ("mask", "Hospital identity, CNN, circular border mask")):
    v = A["siteid"].get(k)
    if v:
        rows.append(f"{lab} & AUC {v['auc'][0]:.3f}; balanced acc.\\ {100*v['bacc'][0]:.1f}\\% \\\\")
write("v3_siteid_rows.tex", rows)
print("written:", sorted(f for f in os.listdir(T) if f.startswith("v3_")))

# ------------------------------------------------ stage-3 selections (validation only)
rows = []
for k, s in S3.items():
    ex = ", ".join(f"{a}={b}" for a, b in (s.get("extra") or {}).items()) or "--"
    lr = f"{s['lr']:g}" if s.get("lr") is not None else "--"
    E = s.get("E", "--")
    rows.append(f"\\texttt{{{k.replace('_', chr(92) + '_')}}} & {lr} & {E} & {ex.replace('_', chr(92) + '_')} & {s.get('round', '--')} & {100*s['val_f1']:.1f} \\\\")
write("v3_selected_rows.tex", rows)

# ------------------------------------------------ exploratory comparisons over 25 splits (unadjusted)
EN = dict(fedavg="FedAvg", fedbn="FedBN", fedper="FedPer", fedrep="FedRep", local="Local")
rows = []
for k, c in A["exploratory"].items():
    if c["n_splits"] != 25:   # five-split comparisons belong to the fold-0 table, not this 25-split one
        continue
    head, comp = k.split(": ")
    a, b = comp.split(" - ")
    lab = head.replace("site0", "Site~1").replace("site1", "Site~2")
    rows.append(f"{lab}: {EN[a]} $-$ {EN[b]} & {100*c['diff']:+.1f} & {iv(c['ci'])} & {c['a_better']}/{c['n_splits']} & {pv(c['p'])} \\\\")
write("v3_explor_rows.tex", rows)
