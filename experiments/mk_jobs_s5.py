"""Stage-5 jobs (optional runs requested in the round-4 review; all fold 0, seeds 100-104).
  now  : C2 clip-only grid extension (lr 1.6, 3.2 at C 0.1 and 1); C2 DP at C=10, eps=8;
         C3 clipping statistics for the selected clip-only arms and the main eps=8 arms;
         C6 local S1 models with every site adapted to KPJ, plus KPJ-only references.
  later: C1 pooled model + per-site fine-tuning; C4 FedAvg + fine-tuning grid; C5 FedAvgM variants.
Usage: python mk_jobs_s5.py OUTDIR"""
import sys, os
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SEEDS = range(100, 105)
DP = "--mode fl --model mnv3_frozen --clients 2 --rounds 40 --local_epochs 1 --bs 128"
F5 = "--mode fl --model fenet5 --clients 2 --extra"


def jobs(name, args):
    return [f"{name}_s{s}|{args} --seed {s}" for s in SEEDS]


now_dp, now_kpj, later = [], [], []
for m in ("local", "fedavg"):  # C2: learning rates above the old grid edge (0.8) for the clip-only arms
    for C in ("0.1", "1"):
        for lr in ("1.6", "3.2"):
            now_dp += jobs(f"v5/dp/{m}/C{C}_lr{lr}", f"{DP} --dp_clip_only --method {m} --dp_clip {C} --lr {lr}")
for m in ("local", "fedavg"):  # C2: noise at eps=8 with the larger clipping norm C=10
    for lr in ("0.1", "0.2", "0.4", "0.8"):
        now_dp += jobs(f"v5/dpc10/{m}/eps8_lr{lr}", f"{DP} --method {m} --dp_eps 8 --dp_clip 10 --lr {lr}")
STATS = {"local": {"C0.1": ("0.1", "0.8"), "C1": ("1", "0.8"), "C10": ("10", "0.8"), "noclip": ("1000000.0", "0.2")},
         "fedavg": {"C0.1": ("0.1", "0.8"), "C1": ("1", "0.8"), "C10": ("10", "0.2"), "noclip": ("1000000.0", "0.1")}}
for m, d in STATS.items():  # C3: reruns of the selected configurations, now logging clipping statistics
    for tag, (C, lr) in d.items():
        now_dp += jobs(f"v5/clipstats/{m}/{tag}_lr{lr}", f"{DP} --dp_clip_only --method {m} --dp_clip {C} --lr {lr}")
    now_dp += jobs(f"v5/clipstats/{m}/eps8_lr0.2", f"{DP} --method {m} --dp_eps 8 --lr 0.2")
now_kpj += jobs("v5/kpj/S1/local/lr0.03_E3", f"{F5} --method local --lr 0.03 --local_epochs 3 --kpj_all --kpj_ref")
ftc = "1:0.0003:full,1:0.003:full,5:0.0003:full,5:0.001:full,5:0.003:full"
later += jobs("v5/centralft/lr0.03_E3", f"--mode central --model fenet5 --extra --method central_ft --lr 0.03 --local_epochs 3 --ft_epochs 1 --ft_lr 0.001 --ft_grid {ftc}")
g = [f"{E}:{lr}:{md}" for E in (1, 5) for lr in ("0.0001", "0.0003", "0.001") for md in ("full", "head", "rs")]
g.remove("1:0.001:full")
later += jobs("v5/ftgrid/S1/lr0.01_E3", f"{F5} --cross_site --method fedavg_ft --lr 0.01 --local_epochs 3 --ft_epochs 1 --ft_lr 0.001 --ft_grid {','.join(g)}")
for nm, a in (("lr0.03_E3_m0.9", "--lr 0.03 --server_mom 0.9"), ("lr0.01_E3_m0.5", "--lr 0.01 --server_mom 0.5"),
              ("lr0.01_E3_m0.9_slr0.3", "--lr 0.01 --server_mom 0.9 --server_lr 0.3")):
    later += jobs(f"v5/fedavgm/S1/{nm}", f"{F5} --method fedavgm --local_epochs 3 {a}")
for n, L in (("now_dp", now_dp), ("now_kpj", now_kpj), ("later", later)):
    open(f"{OUT}/jobs_s5_{n}.txt", "w").write("\n".join(L) + "\n"); print(n, len(L))
# s5d (added after the first stage-5 results: the local clip-only arms selected lr 3.2, the new grid edge):
# lr 6.4 and 12.8 for C 0.1 and 1, both methods -> experiments/jobs_s5d_acc6.txt
