"""Validation convergence of the selected configurations, from the selection log only (no test data).

Usage: python curves_v2.py SELECTED_JSON SELECTED_LOG_CSV PAPER_DIR
Writes PAPER_DIR/figures/v2_curves.pdf: mean pooled validation macro-F1 over five seeds at rounds
10, 20, 30 and 40, for each Fenet5 method at its selected learning rate, local epochs and extras.
"""
import sys, os, csv, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sel = json.load(open(sys.argv[1])); P = sys.argv[3]
log = {}
for r in csv.DictReader(open(sys.argv[2])):
    log[(r["key"], r["config"], int(r["round"]))] = float(r["mean_val_macroF1"])
NAME = dict(central="Centralised", local="Local", fedavg="FedAvg", fedprox="FedProx", scaffold="SCAFFOLD", scaffold_m="SCAFFOLD-m",
            fedbn="FedBN", otofl="AP-FedBN", fedper_head="FedPer-head", fedper="FedPer", fedrep="FedRep", ditto="Ditto", fedla="FedLA")
STYLE = dict(central=("#000000", "-"), local=("#52514E", "--"), fedavg=("#EB6834", "-"), fedprox=("#EB6834", ":"),
             scaffold=("#B8860B", "-"), scaffold_m=("#B8860B", ":"), fedla=("#EB6834", "-."), fedbn=("#2A78D6", "-"),
             otofl=("#2A78D6", ":"), fedper_head=("#1B9E77", ":"), fedper=("#1B9E77", "-"), fedrep=("#7B3294", "-"), ditto=("#7B3294", ":"))
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for j, sc in enumerate(("S1", "S2", "S3")):
    for m in STYLE:
        k = "fenet5/central" if m == "central" else f"fenet5/{sc}/{m}"
        if k not in sel:
            continue
        xs = [r for r in (10, 20, 30, 40) if (k, sel[k]["name"], r) in log]
        ys = [100 * log[(k, sel[k]["name"], r)] for r in xs]
        c, ls = STYLE[m]
        ax[j].plot(xs, ys, color=c, ls=ls, marker="o", ms=2.5, lw=1.1, label=NAME[m])
    ax[j].set_title(sc); ax[j].set_xticks([10, 20, 30, 40]); ax[j].set_xlabel("Round")
ax[0].set_ylabel("Validation macro-F1 (%)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.1, 1, 1))
os.makedirs(f"{P}/figures", exist_ok=True)
plt.savefig(f"{P}/figures/v2_curves.pdf"); print("curves written")
