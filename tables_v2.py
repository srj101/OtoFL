"""Turn ana_v2.json into the LaTeX tables and figures of the revised paper (no number is typed by hand).

Usage: python tables_v2.py ANA_JSON PAPER_DIR
Writes PAPER_DIR/tables/v2_*.tex and PAPER_DIR/figures/v2_*.pdf
"""
import sys, os, json
import numpy as np

A = json.load(open(sys.argv[1])); P = sys.argv[2]
T = os.path.join(P, "tables"); FG = os.path.join(P, "figures")
os.makedirs(T, exist_ok=True); os.makedirs(FG, exist_ok=True)
D = A["describe"]; CLS = ["Normal", "Earwax", "AOM", "COM", "Myringosclerosis"]
NAME = dict(central="Centralised", local="Local", fedavg="FedAvg", fedprox="FedProx", scaffold="SCAFFOLD", scaffold_m="SCAFFOLD-m",
            fedbn="FedBN", otofl="AP-FedBN", fedper_head="FedPer-head", fedper="FedPer", fedrep="FedRep", ditto="Ditto", fedla="FedLA")
ORDER = ["central", "local", "fedavg", "fedprox", "scaffold", "scaffold_m", "fedla", "fedbn", "otofl", "fedper_head", "fedper", "fedrep", "ditto"]


def pm(x, scale=100, d=1):
    if not x or x[0] is None:
        return "--"
    return f"{scale*x[0]:.{d}f} $\\pm$ {scale*x[1]:.{d}f}"


def m1(x, scale=100, d=1):
    return "--" if not x or x[0] is None else f"{scale*x[0]:.{d}f}"


def key(bb, sc, m):
    return f"{bb}/central" if m == "central" else f"{bb}/{sc}/{m}"


def get(k, metric):
    d = D.get(k)
    return d["mean_sd"].get(metric) if d else None


def write(name, body):
    open(os.path.join(T, name), "w").write(body)


def pval(p):
    if p is None:
        return "--"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"  # the smallest attainable value is 1/B (0.0001 or 0.0005)


def _iv(v):
    if v is None or any(x is None or x != x for x in v):
        return "--"
    return f"[{100*v[0]:+.1f}, {100*v[1]:+.1f}]"


def diffrow(c):
    return f"{100*c['diff']:+.1f} & {_iv(c['ci'])} & {_iv(c.get('seed_t_ci'))} & {c['a_better']}/{c['n_seeds']}"


# ---------------------------------------------------------------- main table, Fenet5 S1-S3
rows = []
for m in ORDER:
    cells = []
    for sc in ("S1", "S2", "S3"):
        k = key("fenet5", sc, m)
        cells += [pm(get(k, "f1")), pm(get(k, "f1_sitebal")), m1(get(k, "f1_site1"))]
    rows.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
    if m in ("local", "fedla", "otofl"):
        rows.append(r"\addlinespace[2pt]")
write("v2_main_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- confirmatory
rows = []
for n, c in A["confirmatory"].items():
    nn = n.replace("fedbn", "FedBN").replace("fedavg", "FedAvg").replace("fedper", "FedPer").replace("local", "Local").replace(" - ", " $-$ ")
    rows.append(f"{nn} & {diffrow(c)} & {pval(c['p'])} & {pval(c['p_holm'])} \\\\")
write("v2_conf_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- per-site metrics (S1, two backbones), with denominators
rows = []
for bb, bn in (("fenet5", "Fenet5"), ("mnv3", "MobileNetV3-L")):
    for m in ("central", "local", "fedavg", "fedbn", "fedper"):
        k = key(bb, "S1", m)
        if k not in D:
            continue
        g = lambda x: get(k, x)
        rows.append(f"{bn} & {NAME[m]} & {pm(g('f1_site0'))} & {pm(g('bacc_site0'))} & {m1(g('mcc_site0'))} & "
                    f"{pm(g('f1_site1'))} & {pm(g('bacc_site1'))} & {m1(g('mcc_site1'))} & {pm(g('f1_sitebal'))} \\\\")
    rows.append(r"\addlinespace[2pt]")
write("v2_site_rows.tex", "\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- Site-2 per-class counts (S1), summed over seeds
rows = []
for m in ("central", "local", "fedavg", "fedbn", "fedper"):
    k = key("fenet5", "S1", m); pc = D[k]["perclass_summed"].get("site1", {})
    cells = []
    for c in ("Normal", "AOM", "Earwax", "COM"):
        v = pc.get(c)
        if not v:
            cells.append("--"); continue
        sens = f"{100*v['sens']:.0f}" if v["sens"] is not None else "--"
        ppv = f"{100*v['ppv']:.0f}" if v["ppv"] is not None else "--"
        cells.append(f"{v['tp']}/{v['tp']+v['fn']} ({sens}; {ppv})")
    rows.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
write("v2_site2class_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- AOM operating point at Site 2
rows = []
for m in ("central", "local", "fedavg", "fedbn", "fedper", "ditto", "fedrep"):
    k = key("fenet5", "S1", m); t = A["threshold"].get(k)
    if not t or not t["n_seeds"]:
        continue
    def r(v):
        f = lambda x: "--" if x is None else f"{100*x:.0f}"
        return f"{v['tp']}/{v['tp']+v['fn']} & {f(v['sens'])} & {f(v['spec'])} & {f(v['ppv'])} & {f(v['npv'])}"
    rows.append(f"{NAME[m]} & {r(t['default'])} & {r(t['validated'])} \\\\")
write("v2_aom_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- external: untouched cohort and KPJ
rows = []
for m in ("central", "local", "fedavg", "fedbn", "otofl", "fedper", "fedrep", "ditto"):
    k = key("fenet5", "S1", m); e = A["extra"].get(k)
    if not e:
        continue
    u = e.get("untouched", {})
    z0, z1 = e.get("kpj_site0", {}), e.get("kpj_site1", {})
    rows.append(f"{NAME[m]} & {pm(u.get('f1'))} & {pm(u.get('bacc'))} & {pm(z0.get('f1'))} & {pm(z1.get('f1')) if z1 else '--'} & "
                f"{pm(e.get('kpj_adabn', {}).get('f1'))} & {pm(e.get('kpj_ft', {}).get('f1'))} \\\\")
write("v2_external_rows.tex", "\n".join(rows) + "\n")
# AOM on the untouched cohort
rows = []
for m in ("central", "local", "fedavg", "fedbn", "fedper"):
    k = key("fenet5", "S1", m); e = A["extra"].get(k, {}).get("untouched")
    if not e:
        continue
    cells = []
    for c in ("Normal", "AOM", "Earwax", "Myringosclerosis"):
        v = e["perclass_summed"].get(c)
        if not v:
            cells.append("--"); continue
        ppv = "--" if v["ppv"] is None else f"{100*v['ppv']:.0f}"
        cells.append(f"{v['tp']}/{v['tp']+v['fn']} ({100*v['sens']:.0f}; {ppv})")
    rows.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
write("v2_untouched_class_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- MobileNetV3-L vs Fenet5
rows = []
for m in ("central", "local", "fedavg", "fedbn", "fedper"):
    cells = []
    for sc in ("S1", "S2", "S3"):
        cells += [pm(get(key("fenet5", sc, m), "f1")), pm(get(key("mnv3", sc, m), "f1"))]
    rows.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
write("v2_backbone_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- S4 three hospitals
rows = []
for m in ("central", "local", "fedavg", "fedbn", "fedper"):
    k = "fenet5/S4central" if m == "central" else f"fenet5/S4/{m}"
    if k not in D:
        continue
    g = lambda x: get(k, x)
    rows.append(f"{NAME[m]} & {pm(g('f1'))} & {pm(g('f1_site0'))} & {pm(g('f1_site1'))} & {pm(g('f1_site2'))} & {pm(g('f1_sitebal'))} \\\\")
write("v2_s4_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- resources (S1 and S2, selected configurations)
rows = []
for sc in ("S1", "S2"):
    for m in ("central", "local", "fedavg", "fedbn", "fedper", "ditto", "scaffold"):
        k = key("fenet5", sc, m)
        if m == "central" and sc != "S1":
            continue
        r = A["resources"].get(k)
        if not r:
            continue
        K = int(r["K"]); comm = (r["MB_up"] + r["MB_down"])
        sh = "--" if m in ("central", "local") else f"{int(r['shared'])/1e3:.0f}"; lo = "--" if m in ("central", "local") else f"{(int(r['total']) if m == 'ditto' else int(r['local']))/1e3:.1f}"  # Ditto keeps a whole personal model
        rows.append(f"{sc if m != 'central' else '--'} & {NAME[m]} & {r['lr']:g} & {int(r['E'])} & {int(r['rounds_used'])} & {r['exposures']/1e3:.1f} & {r['steps']/1e3:.2f} & "
                    f"{comm:.0f} & {comm/max(K,1):.0f} & {sh} & {lo} & {r['time_s_full']/60:.1f} \\\\")
    rows.append(r"\addlinespace[2pt]")
write("v2_resources_rows.tex", "\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- DP
rows = []
for e in (0, 2, 4, 8):
    for m in ("local", "fedavg"):
        k = f"dp/{m}/eps{e}"
        if k not in D:
            continue
        g = lambda x: get(k, x); dp = A["dp"].get(k) or {}; th = A["threshold"].get(k, {}).get("default", {})
        eps = "--" if not dp else " / ".join(f"{x:.2f}" for x in dp["eps_spent_per_client"])
        sig = "--" if not dp else " / ".join(f"{x:.2f}" for x in dp["sigma_per_client"])
        aom = "--" if not th or th.get("sens") is None else f"{th['tp']}/{th['tp']+th['fn']} ({100*th['sens']:.0f})"
        lbl = "non-private" if e == 0 else f"{e}"
        rows.append(f"{lbl} & {'DP-' if e else ''}{'Local' if m == 'local' else 'FedAvg'} & {D[k]['selected']['lr']:g} & {sig} & {eps} & "
                    f"{pm(g('f1'))} & {pm(g('f1_site0'))} & {pm(g('f1_site1'))} & {aom} \\\\")
    rows.append(r"\addlinespace[2pt]")
write("v2_dp_rows.tex", "\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- shortcuts
S2 = A.get("stage2", {}); SD = S2.get("describe", {})
_cs = list(A.get("color", {}).get("per_seed", {}).values())
col = {k: [float(np.mean([s[k] for s in _cs])), float(np.std([s[k] for s in _cs], ddof=1))] for k in (_cs[0] if _cs else {})}
lines = []
si = A["siteid"]
lines.append(f"Hospital identity, CNN, all classes & AUC {m1(si['all']['auc'], 1, 3)}; balanced acc.\\ {m1(si['all']['bacc'])}\\% \\\\")
lines.append(f"Hospital identity, CNN, shared classes & AUC {m1(si['shared']['auc'], 1, 3)}; balanced acc.\\ {m1(si['shared']['bacc'])}\\% \\\\")
if col:
    lines.append(f"Hospital identity, colour statistics only & AUC {m1(col.get('site_auc_all'), 1, 3)} (shared classes {m1(col.get('site_auc_shared'), 1, 3)}) \\\\")
    lines.append(f"Diagnosis, colour statistics only & macro-F1 {m1(col.get('dx_pooled_f1'))} (Site 1 {m1(col.get('dx_pooled_f1_site0'))}; Site 2 {m1(col.get('dx_pooled_f1_site1'))}) \\\\")
write("v2_shortcut_rows.tex", "\n".join(lines) + "\n")
rows = []
for m in ("central", "local", "fedbn", "fedper"):
    ref = key("fenet5", "S1", m)
    cells = [pm(get(ref, "f1"))]
    for fl in ("gray", "mask"):
        d = SD.get(f"{fl}/{m}"); cells.append(pm(d["mean_sd"]["f1"]) if d else "--")
    rows.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
write("v2_graymask_rows.tex", "\n".join(rows) + "\n")
rows = []
for m in ("central", "local", "fedavg", "fedbn", "fedper"):
    d = SD.get(f"shared/{m}")
    if d:
        g = d["mean_sd"]
        rows.append(f"{NAME[m]} & {pm(g['f1'])} & {pm(g.get('f1_site0'))} & {pm(g.get('f1_site1'))} & {pm(g.get('f1_sitebal'))} \\\\")
write("v2_shared_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- prior shift (S2, S3 and alpha variants): own vs common test
rows = []
for lab, src in (("S3 (IID)", None), ("S2, $\\alpha=1.0$", "alpha1.0"), ("S2, $\\alpha=0.3$", None), ("S2, $\\alpha=0.1$", "alpha0.1")):
    for m in ("local", "fedavg", "fedbn", "fedper", "ditto"):
        if src is None:
            k = key("fenet5", "S3" if lab.startswith("S3") else "S2", m); d = D.get(k)
        else:
            d = SD.get(f"{src}/{m}")
        if not d:
            continue
        g = d["mean_sd"]
        rows.append(f"{lab} & {NAME[m]} & {pm(g['f1'])} & {pm(g.get('client_bal_f1_own'))} & {pm(g.get('client_bal_f1_common'))} & {m1(g.get('client_worst_f1_common'))} \\\\")
    if rows and rows[-1] != r"\addlinespace[2pt]":
        rows.append(r"\addlinespace[2pt]")
write("v2_prior_rows.tex", "\n".join(rows[:-1] if rows and rows[-1].startswith("\\addlinespace") else rows) + "\n")

# ---------------------------------------------------------------- supplement: tau sensitivity, selected configs, exploratory list, clients
rows = []
for g in ("g_0.967", "g_0.95", "g_0.93"):
    for m in ("central", "local", "fedavg", "fedbn", "fedper"):
        d = D.get(key("fenet5", "S1", m)) if g == "g_0.95" else SD.get(f"{g}/{m}")
        if d:
            rows.append(f"{g[2:]} & {NAME[m]} & {pm(d['mean_sd']['f1'])} & {pm(d['mean_sd'].get('f1_sitebal'))} \\\\")
    rows.append(r"\addlinespace[2pt]")
write("v2_tau_rows.tex", "\n".join(rows[:-1]) + "\n")
rows = []
for k in sorted(D):
    s = D[k]["selected"]; ex = ", ".join(f"{a}={b:g}" for a, b in s.get("extra", {}).items()).replace("_", "\\_")
    rows.append(f"\\texttt{{{k.replace('_', chr(92)+'_')}}} & {s['lr']:g} & {s['E']} & {ex or '--'} & {s['round']} & {100*s['val_f1']:.1f} \\\\")
write("v2_selected_rows.tex", "\n".join(rows) + "\n")
rows = []
EX = dict(A["exploratory"]); EX.update({("Stage 2: " + k): v for k, v in S2.get("exploratory", {}).items()})
for n, c in EX.items():
    rows.append(f"{n.replace('_', chr(92)+'_').replace(' - ', ' $-$ ')} & {diffrow(c)} & {pval(c['p'])} \\\\")
write("v2_explor_rows.tex", "\n".join(rows) + "\n")
rows = []
for sc in ("S2", "S3"):
    cl = D[key("fenet5", sc, "fedper")]["clients"]
    for i in range(len(cl["site"])):
        cc = cl["classes"][i]
        rows.append(f"{sc} & {i+1} & {cl['site'][i]+1} & {cl['ntrain'][i]} & {cl['nval'][i]} & {cl['ntest'][i]} & " + " & ".join(str(x) for x in cc) + r" \\")
    rows.append(r"\addlinespace[2pt]")
write("v2_clients_rows.tex", "\n".join(rows[:-1]) + "\n")
# seed-level confirmatory differences
rows = []
for n, c in A["confirmatory"].items():
    nn = n.replace(" - ", " $-$ ")
    rows.append(f"{nn} & " + " & ".join(f"{100*x:+.1f}" for x in c["seed_diffs"]) + r" \\")
write("v2_seeddiff_rows.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#2A78D6", "#EB6834", "#52514E"

# Fig: per-site macro-F1 of all Fenet5 methods in S1, with seed dots
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for j, sc in enumerate(("S1", "S2", "S3")):
    ms = [m for m in ORDER if key("fenet5", sc, m) in D]
    x = np.arange(len(ms))
    for off, site, col, lab in ((-0.18, 0, C1, "Site 1 (Chile)"), (0.18, 1, C2, "Site 2 (Turkey)")):
        vals = [D[key("fenet5", sc, m)]["mean_sd"][f"f1_site{site}"][0] * 100 for m in ms]
        ax[j].bar(x + off, vals, 0.34, color=col, label=lab, alpha=0.85)
        for i, m in enumerate(ms):
            pts = [v[f"f1_site{site}"] * 100 for v in D[key("fenet5", sc, m)]["per_seed"].values()]
            ax[j].scatter(np.full(len(pts), i + off), pts, s=4, color="k", zorder=3)
    ax[j].set_xticks(x); ax[j].set_xticklabels([NAME[m] for m in ms], rotation=70, ha="right", fontsize=6.5)
    ax[j].set_title(sc); ax[j].set_ylim(0, 100)
ax[0].set_ylabel("Macro-F1 at the site (%)"); ax[0].legend(frameon=False, fontsize=7, loc="upper left")
plt.tight_layout(); plt.savefig(f"{FG}/v2_persite.pdf"); plt.close()

# Fig: raw confusion counts at Site 2 (S1), summed over seeds
ms = ["local", "fedavg", "fedbn", "fedper"]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1))
for j, m in enumerate(ms):
    C = np.array(D[key("fenet5", "S1", m)]["confusion_summed"]["site1"])
    keep = [i for i in range(5) if C[i].sum() > 0]
    Cs = C[np.ix_(keep, keep)]
    ax[j].imshow(Cs / np.maximum(Cs.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for a in range(len(keep)):
        for b in range(len(keep)):
            ax[j].text(b, a, str(Cs[a, b]), ha="center", va="center", fontsize=6.5, color="white" if Cs[a, b] / max(Cs[a].sum(), 1) > 0.6 else "black")
    lab = [["Normal", "Wax", "AOM", "COM", "Myr."][i] for i in keep]
    ax[j].set_xticks(range(len(keep))); ax[j].set_xticklabels(lab, rotation=60, fontsize=6)
    ax[j].set_yticks(range(len(keep))); ax[j].set_yticklabels(lab if j == 0 else [], fontsize=6)
    ax[j].set_title(NAME[m], fontsize=8)
ax[0].set_ylabel("True class"); fig.text(0.5, 0.01, "Predicted class", ha="center")
plt.tight_layout(); plt.savefig(f"{FG}/v2_confusion.pdf"); plt.close()

# Fig: privacy-utility, pooled and per site, DP-local vs DP-FedAvg
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=False)
for j, (met, title) in enumerate((("f1", "Pooled"), ("f1_site0", "Site 1 (Chile)"), ("f1_site1", "Site 2 (Turkey)"))):
    for m, col, lab in (("local", C2, "DP-local"), ("fedavg", C1, "DP-FedAvg")):
        xs, ys, es = [], [], []
        for e in (2, 4, 8):
            v = get(f"dp/{m}/eps{e}", met)
            if v and v[0] is not None:
                xs.append(e); ys.append(100 * v[0]); es.append(100 * v[1])
        ax[j].errorbar(xs, ys, yerr=es, marker="o", ms=3, color=col, label=lab, capsize=2)
        v0 = get(f"dp/{m}/eps0", met)
        if v0 and v0[0] is not None:
            ax[j].axhline(100 * v0[0], color=col, ls=":", lw=1)
    ax[j].set_xscale("log", base=2); ax[j].set_xticks([2, 4, 8]); ax[j].set_xticklabels(["2", "4", "8"])
    ax[j].set_xlabel(r"target $\varepsilon$ ($\delta=10^{-4}$)"); ax[j].set_title(title)
ax[0].set_ylabel("Macro-F1 (%)"); ax[0].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(f"{FG}/v2_privacy.pdf"); plt.close()
print("tables and figures written")
