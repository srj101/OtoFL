"""Stage-4 job lists (round-3 review additions). usage: python mk_jobs_s4.py  -> jobs_s4_acc{N}.txt in kaggle_ops
C1 centralised training over the 25 splits (folds 1-4; fold 0 = main-stage runs)
C2 DP controls: clipping-only arm over clipping norms and a wider learning-rate grid, plus a
   Poisson-sampled, unclipped, noise-free arm (same batch sampling and step count as DP)
C3 FedAvg followed by local fine-tuning (S1, fold 0)
C4 group-norm references: local and centralised training with the GN backbone (S1, fold 0)
C5 FedAvg with E=5 for 80 rounds, and FedAvgM (server momentum 0.9) (S1, fold 0)"""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../kaggle_ops")
SEEDS = range(100, 105)
S1 = "--clients 2 --extra"
acc = {1: [], 2: [], 4: [], 7: []}
# acc4: longest jobs first (E5 x 80 rounds), then centralised over folds 1-4
for s in SEEDS:
    acc[4].append((f"v4/e5r80/S1/fedavg/s{s}", f"--mode fl --model fenet5 --method fedavg {S1} --lr 0.01 --local_epochs 5 --rounds 80 --ckpt_every 10 --seed {s}"))
for f in range(1, 5):
    for s in SEEDS:
        acc[4].append((f"v4/cv/central/s{s}_f{f}", f"--mode central --model fenet5 --lr 0.03 --local_epochs 3 --extra --seed {s} --fold {f}"))
# acc1: DP controls (frozen MobileNetV3 head, as in the main DP analysis)
dp = "--mode fl --model mnv3_frozen --clients 2 --rounds 40 --local_epochs 1 --bs 128 --dp_clip_only"
for m in ("local", "fedavg"):
    for C, tag in ((0.1, "C0.1"), (10, "C10"), (1e6, "noclip")):
        for lr in (0.1, 0.2, 0.4, 0.8):
            for s in SEEDS:
                acc[1].append((f"v4/dp/{m}/{tag}_lr{lr}_s{s}", f"{dp} --method {m} --dp_clip {C} --lr {lr} --seed {s}"))
    for lr in (0.4, 0.8):
        for s in SEEDS:
            acc[1].append((f"v4/dp/{m}/C1_lr{lr}_s{s}", f"{dp} --method {m} --dp_clip 1 --lr {lr} --seed {s}"))
# acc2: FedAvg + local fine-tuning (FedAvg's selected configuration), FedAvgM
for ftlr in (0.001, 0.003):
    for s in SEEDS:
        acc[2].append((f"v4/ft/S1/ftlr{ftlr}_s{s}", f"--mode fl --model fenet5 --method fedavg_ft {S1} --cross_site --lr 0.01 --local_epochs 3 --ft_epochs 1 --ft_lr {ftlr} --seed {s}"))
for lr in (0.003, 0.01):
    for s in SEEDS:
        acc[2].append((f"v4/fedavgm/S1/lr{lr}_E3_s{s}", f"--mode fl --model fenet5 --method fedavgm {S1} --lr {lr} --local_epochs 3 --server_mom 0.9 --seed {s}"))
# acc7: GN references, same 2x2 grid as every other method (E3 first: longer)
for E in (3, 1):
    for lr in (0.01, 0.03):
        for s in SEEDS:
            acc[7].append((f"v4/gn/S1/local/lr{lr}_E{E}_s{s}", f"--mode fl --model fenet5_gn --method local {S1} --lr {lr} --local_epochs {E} --seed {s}"))
            acc[7].append((f"v4/gn/central/lr{lr}_E{E}_s{s}", f"--mode central --model fenet5_gn --lr {lr} --local_epochs {E} --extra --seed {s}"))
for a, js in acc.items():
    open(f"{OUT}/jobs_s4_acc{a}.txt", "w").write("".join(f"{n}|{c}\n" for n, c in js))
    print(a, len(js))
