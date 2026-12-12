"""Row files for the stage-5 analyses (ana_v5.json). Usage: python tables_v5.py ana_v5.json PAPER_DIR
Run after tables_v3.py / tables_v4.py: it also blanks the fold-0-only S2 FedRep cell of tab:cv (one evidence tier per table)."""
import json, sys, os, re
A = json.load(open(sys.argv[1])); P = sys.argv[2]; T = os.path.join(P, "tables")
def write(name, rows):
    open(os.path.join(T, name), "w").write("\n".join(rows) + "\n"); print("wrote", name, len(rows))
f1 = lambda x: f"{100*x:.1f}"
iv = lambda c: f"[{100*c[0]:+.1f}, {100*c[1]:+.1f}]".replace("+0.0,", "0.0,").replace("-0.0,", "0.0,")
pf = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
pc = lambda x: f"{100*x:.0f}"
NAME = dict(local="Local", fedavg="FedAvg", fedbn="FedBN", fedper="FedPer", fedrep="FedRep", central="Centralised")
def comp(n):
    sc, c = n.split(": "); a, b = c.split(" - "); return sc.replace("Untouched Site 2", "Untouched"), f"{NAME[a]} $-$ {NAME[b]}"

# ---- tab:s-stats2: selection-clean checks and the per-repeat check
rows = []
F0, CL, RP = A["B1"]["fold0_J5"], A["B1"]["folds1to4_clean"], A["B2"]["per_repeat"]
for n in RP:
    sc, c = comp(n); cells = []
    for D in (F0, CL, RP):
        x = D.get(n); cells.append(f"{100*x['diff']:+.1f} {iv(x['ci'])} & {pf(x['p_holm'])}" if x else "-- & --")
    rows.append(f"{sc} & {c} & " + " & ".join(cells) + " \\\\")
write("v5_stats2_rows.tex", rows)

# ---- tab:s-oppoint: AOM operating points at Site 2 and on the untouched cohort
rows = []
for m, v in A["B3"].items():
    t = v["threshold"]; s = v["site2/validated"]; u = v["untouched/validated"]; fx = v["site2/fixed_median"]; C = s["counts"]
    au = A["B11"][m]["untouched_aom_auc"]
    rows.append(f"{NAME[m]} & {t['median']:.2f} ({t['range'][0]:.2f}--{t['range'][1]:.2f}) & {C['tp']}/{C['fn']}/{C['fp']}/{C['tn']} & "
                f"{pc(s['sens'])} ({pc(s['sens_ci'][0])}--{pc(s['sens_ci'][1])}) & {pc(s['sens_split']['iqr'][0])}--{pc(s['sens_split']['iqr'][1])} & "
                f"{pc(s['spec'])} ({pc(s['spec_ci'][0])}--{pc(s['spec_ci'][1])}) & {pc(fx['sens'])}/{pc(fx['spec'])} & "
                f"{pc(s['ppv_at_5'])}/{pc(s['ppv_at_7'])}/{pc(s['ppv_at_20'])} & {100*s['npv_at_5']:.1f}/{100*s['npv_at_7']:.1f}/{100*s['npv_at_20']:.1f} & "
                f"{pc(u['sens'])} ({pc(u['sens_ci'][0])}--{pc(u['sens_ci'][1])}) & {pc(u['spec'])} & {100*au[0]:.0f} $\\pm$ {100*au[1]:.0f} \\\\")
write("v5_oppoint_rows.tex", rows)

# ---- tab:s-kpj: fine-tuned starts at KPJ (fold 0, paired by seed)
rows = []
M = A["B4"]["kpj_ft_means"]
order = [("central", "Centralised (both hospitals)"), ("fedbn", "FedBN (merged)"), ("fedavg", "FedAvg"), ("fedper", "FedPer (merged)"),
         ("local", "Local, Turkish model"), ("local_chile", "Local, Chilean model"),
         ("kpj_only_fenet5_E5", "KPJ only, Fenet5, 5 epochs"), ("kpj_only_fenet5_E30", "KPJ only, Fenet5, 30 epochs"),
         ("kpj_only_mobilenet_v3_large_E5", "KPJ only, MobileNetV3-L (ImageNet), 5 epochs"), ("kpj_only_mobilenet_v3_large_E30", "KPJ only, MobileNetV3-L (ImageNet), 30 epochs")]
for k, lab in order:
    if k not in M:
        continue
    vs = lambda ref: A["B4"].get(f"kpj_ft {k} - {ref}") if k != ref else None
    def cell(x):
        return f"{100*x['diff']:+.1f} {iv(x['corrected']['ci'])}" if x else "--"
    fb = A["B4"].get(f"kpj_ft fedbn - {k}")
    rows.append(f"{lab} & {f1(M[k][0])} $\\pm$ {f1(M[k][1])} & {cell(vs('local'))} & {cell(fb)} \\\\")
ch = A["B11"]["kpj_chance"]
rows.append("\\addlinespace[2pt]")
rows.append(f"Majority class & {f1(ch['majority'][0])} $\\pm$ {f1(ch['majority'][1])} & -- & -- \\\\")
rows.append(f"Stratified random & {f1(ch['stratified_random'][0])} $\\pm$ {f1(ch['stratified_random'][1])} & -- & -- \\\\")
write("v5_kpj_rows.tex", rows)

# ---- tab:s-fold0x: group normalisation decomposition and matched budget (fold 0, J=5)
rows = []
for k, v in A["B8"].items():
    x = v["f1"] if "f1" in v else v
    rows.append(f"{k.replace('fedavg', 'FedAvg').replace('central', 'centralised').replace(' - ', ' $-$ ')} & {100*x['diff']:+.1f} {iv(x['ci'])} & {pf(x['p'])}"
                + (f" & {100*v['f1_site1']['diff']:+.1f} {iv(v['f1_site1']['ci'])}" if "f1_site1" in v else " & --") + " \\\\")
rows.append("\\addlinespace[2pt]")
for k, v in A["B9"].items():
    rows.append(f"{k.replace('fedbn', 'FedBN').replace('fedavg', 'FedAvg').replace(' - ', ' $-$ ')} & {100*v['f1']['diff']:+.1f} {iv(v['f1']['ci'])} & {pf(v['f1']['p'])} & "
                f"{100*v['f1_site1']['diff']:+.1f} {iv(v['f1_site1']['ci'])} \\\\")
write("v5_fold0x_rows.tex", rows)

# ---- tab:cv: S2 FedRep exists on fold 0 only -> blank it here (it is in tab:main)
p = os.path.join(T, "v3_cv_rows.tex"); s = open(p).read()
s = re.sub(r"(FedRep & [^&]+& [^&]+& [^&]+& )[^&]*\$\^\{a\}\$ & [^&]+& [^&]+& ", r"\1\\multicolumn{3}{c}{\\emph{fold~0 only}} & ", s)
open(p, "w").write(s); print("patched v3_cv_rows.tex")

# ---- tab:s-s1extra: replace the stage-4 FedAvgM and fine-tuning rows with the widened stage-5 grids; add pooled + fine-tuning
C = A.get("C", {})
pm5 = lambda m: f"{100*m[0]:.1f} $\\pm$ {100*m[1]:.1f}" if m else "--"
d5 = lambda c: f"{100*c['diff']:+.1f} {iv(c['ci'])}" if c else "--"
def sel5(v):
    s = v["sel"].split(" {")[0].split("/")[-1].replace("_", " ")
    fv = re.search(r"'ft_var': '(\d+):([\d.]+):(\w+)'", v["sel"])
    return s + (f"; FT {fv.group(1)} ep, lr {fv.group(2)}, {fv.group(3)}" if fv else "")
def row5(lab, k):
    v = C.get(k)
    if not v:
        return None
    ms = v["cell"]["mean_sd"]; a = v["aom_site1"]
    vs = (C.get(f"{k} - local") or {}).get("f1"); vb = (C.get(f"{k} - fedbn") or {}).get("f1")
    return f"{lab} & {sel5(v)} & {pm5(ms.get('f1'))} & {pm5(ms.get('f1_site1'))} & {pm5(ms.get('f1_untouched'))} & {a['tp']}/{a['n']} & {d5(vs)} & {d5(vb)} \\\\"
p = os.path.join(T, "v4_s1extra_rows.tex"); L = open(p).read().splitlines()
new = {"FedAvgM": row5("FedAvgM (server momentum)", "fedavgm"), "FedAvg + local": row5("FedAvg + local fine-tuning", "fedavg_ft")}
L = [next((r for key, r in new.items() if r and l.startswith(key)), l) for l in L]
r = row5("Centralised + local fine-tuning", "centralft")
if r and not any(l.startswith("Centralised + local") for l in L):
    L.insert(next((i for i, l in enumerate(L) if l.startswith("Local, group")), len(L)), r)
open(p, "w").write("\n".join(L) + "\n"); print("patched v4_s1extra_rows.tex")

# ---- tab:cross: add FedAvg followed by local fine-tuning (selected stage-5 variant)
cr = (C.get("fedavg_ft") or {}).get("cross")
if cr:
    p = os.path.join(T, "v3_cross_rows.tex"); L = [l for l in open(p).read().splitlines() if not l.startswith("FedAvg + local")]
    a = cr["chile_model_turkish_aom"]
    L.insert(2, f"FedAvg + local fine-tuning & {pm5(cr['chile_model_on_turkey_f1'])} & {a['tp']}/{a['n']} & {pm5(cr['turkey_model_on_chile_f1'])} \\\\")
    open(p, "w").write("\n".join(L) + "\n"); print("patched v3_cross_rows.tex")

# ---- tab:s-dpclip: clipping controls with the learning-rate grid extended to 12.8 (stage 5), and DP at C=10, eps=8
CLAB = {"C0.1": "$C=0.1$", "C1": "$C=1$", "C10": "$C=10$", "noclip": "no clipping"}
rows = []
for m in ("local", "fedavg"):
    for tag in ("C0.1", "C1", "C10", "noclip"):
        v = C.get(f"dp {m} {tag}")
        if not v:
            continue
        cl = v["cell"]; a = cl["aom_site1"]
        rows.append(f"{NAME[m]} & {CLAB[tag]} & {v['sel'].split('@')[0].replace('_', ' ')} & {pm5(cl['f1'])} & {pm5(cl['f1_site1'])} & {a['tp']}/{a['n']} & {d5(v['vs_nonprivate'])} \\\\")
rows.append("\\midrule")
for m in ("local", "fedavg"):
    v = C.get(f"dpc10 {m}")
    if v:
        cl = v["cell"]; a = cl["aom_site1"]
        rows.append(f"DP-{NAME[m]}, $\\varepsilon=8$ & $C=10$ & {v['sel'].split('@')[0].replace('_', ' ')} & {pm5(cl['f1'])} & {pm5(cl['f1_site1'])} & {a['tp']}/{a['n']} & {d5(v['vs_nonprivate'])} \\\\")
write("v4_dpclip_rows.tex", rows)

# ---- tab:s-clipstats: share of per-example gradients clipped, by class (Site 2 and Site 1 training images, all steps, five seeds)
CL5 = ["Normal", "Earwax", "AOM", "COM", "Myringosclerosis"]
rows = []
for m in ("local", "fedavg"):
    for key, lab in ((f"clipstats {m} C0.1 selected", "$C=0.1$, selected"), (f"clipstats {m} C1 selected", "$C=1$, selected"),
                     (f"clipstats {m} C1_lr0.8", "$C=1$, lr 0.8"), (f"clipstats {m} C10", "$C=10$"), (f"clipstats {m} eps8", "DP $\\varepsilon=8$, $C=1$")):
        k = next((x for x in C if x.startswith(key)), None)
        if not k:
            continue
        pc_ = C[k]["per_class"]; lr = re.search(r"lr([\d.]+)", k).group(1)
        rows.append(f"{NAME[m]} & {lab} & {lr} & " + " & ".join(pc(pc_[c]['clipped']) for c in CL5) + " & " +
                    " & ".join(f"{pc_[c]['mean_norm']:.1f}" for c in ("Normal", "AOM")) + " \\\\")
write("v5_clipstats_rows.tex", rows)
