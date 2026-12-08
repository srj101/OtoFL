"""Stage-3 job lists (pre-submission review additions; see code/PROTOCOL_v3_addendum.md).
usage: python mk_jobs_s3.py A|A2|B   -> writes jobs_s3{A,B}_all.txt and per-account splits jobs_s3{A,B}_acc{N}.txt"""
import json, os, sys
K = os.path.dirname(os.path.abspath(__file__))
phase = sys.argv[1]
SEL = json.load(open(f"{K}/selected_v2.json"))
SEEDS = range(100, 105)
SCEN = {"S1": "--clients 2 --extra", "S2": "--clients 10 --alpha 0.3", "S3": "--clients 10 --alpha 0"}
SHARED = "--clients 2 --classes_keep 0,1,3 --match_prior"
ACCS = [5] if phase == "A2" else [1, 2, 3, 4, 6, 7]


def cfg_args(c):
    a = f"--lr {c['lr']} --local_epochs {c['E']}"
    for k, v in c.get("extra", {}).items():
        a += f" --{k} {v}"
    return a


def cname(lr, E):
    return f"lr{lr}_E{E}"


jobs = []
if phase == "A":
    # 1. complete 5x5 repeated grouped cross-validation for the confirmatory cells (fold 0 = existing runs)
    for s, sa in SCEN.items():
        for m in ("local", "fedavg", "fedbn", "fedper") + (("fedrep",) if s in ("S1", "S3") else ()):
            c = SEL[f"fenet5/{s}/{m}"]
            for seed in SEEDS:
                for f in range(1, 5):
                    jobs.append((f"v3/cv/{s}/{m}/s{seed}_f{f}", f"--mode fl --model fenet5 --method {m} {sa} {cfg_args(c)} --seed {seed} --fold {f}"))
    # 2. normalisation controls: FedAvg+AdaBN uses FedAvg's selected configuration (all 25 splits);
    #    SiloBN and FedAvg-GroupNorm get the same 2x2 validation grid as every other method (fold 0)
    for s, sa in SCEN.items():
        c = SEL[f"fenet5/{s}/fedavg"]
        for seed in SEEDS:
            for f in range(5):
                jobs.append((f"v3/cv/{s}/fedavg_adabn/s{seed}_f{f}", f"--mode fl --model fenet5 --method fedavg_adabn {sa} {cfg_args(c)} --seed {seed} --fold {f}"))
        for lr in (0.01, 0.03):
            for E in (1, 3):
                for seed in SEEDS:
                    jobs.append((f"v3/grid/{s}/silobn/{cname(lr, E)}_s{seed}", f"--mode fl --model fenet5 --method silobn {sa} --lr {lr} --local_epochs {E} --seed {seed}"))
                    jobs.append((f"v3/grid/{s}/fedavg_gn/{cname(lr, E)}_s{seed}", f"--mode fl --model fenet5_gn --method fedavg {sa} --lr {lr} --local_epochs {E} --seed {seed}"))
    # 3. DP: per-client noise for DP-FedAvg, and a clipping-only control (no noise)
    dp = "--mode fl --model mnv3_frozen --clients 2 --rounds 40 --local_epochs 1 --bs 128"
    for lr in (0.05, 0.1, 0.2):
        for seed in SEEDS:
            for eps in (2, 4, 8):
                jobs.append((f"v3/dp/fedavg_own/eps{eps}_lr{lr}_s{seed}", f"{dp} --method fedavg --lr {lr} --dp_eps {eps} --dp_sigma own --seed {seed}"))
            for m in ("fedavg", "local"):
                jobs.append((f"v3/dp/{m}/clip_lr{lr}_s{seed}", f"{dp} --method {m} --lr {lr} --dp_clip_only --seed {seed}"))
    # 4. shared-class analysis: re-select configurations on the shared task itself (2x2 grid, fold 0)
    for m in ("local", "fedavg", "fedbn", "fedper"):
        for lr in (0.01, 0.03):
            for E in (1, 3):
                for seed in SEEDS:
                    jobs.append((f"v3/grid/shared/{m}/{cname(lr, E)}_s{seed}", f"--mode fl --model fenet5 --method {m} {SHARED} --lr {lr} --local_epochs {E} --seed {seed}"))
    # 5. longer training (80 rounds) for the global methods, selected configuration, fold 0
    for s, sa in SCEN.items():
        for m in ("fedavg", "fedbn", "fedprox"):
            c = SEL[f"fenet5/{s}/{m}"]
            for seed in SEEDS:
                jobs.append((f"v3/long/{s}/{m}/s{seed}", f"--mode fl --model fenet5 --method {m} {sa} {cfg_args(c)} --rounds 80 --seed {seed}"))
    # 6. grid-edge check: one step beyond the selected learning rate and E = 5, fold 0
    for s, sa in SCEN.items():
        for m in ("local", "fedavg", "fedbn", "fedper"):
            c = SEL[f"fenet5/{s}/{m}"]
            lr2 = 0.003 if c["lr"] == 0.01 else 0.1
            for lr, E in ((lr2, c["E"]), (c["lr"], 5)):
                for seed in SEEDS:
                    jobs.append((f"v3/edge/{s}/{m}/{cname(lr, E)}_s{seed}", f"--mode fl --model fenet5 --method {m} {sa} --lr {lr} --local_epochs {E} --seed {seed}"))
elif phase == "A2":
    # 7. FedRS (restricted softmax for classes a client lacks): same 2x2 grid, fold 0
    for s, sa in SCEN.items():
        for lr in (0.01, 0.03):
            for E in (1, 3):
                for seed in SEEDS:
                    jobs.append((f"v3/grid/{s}/fedrs/{cname(lr, E)}_s{seed}", f"--mode fl --model fenet5 --method fedrs {sa} --lr {lr} --local_epochs {E} --seed {seed}"))
    # 8. frozen foundation encoder (DINOv2 ViT-S/14) with a linear head: local, FedAvg, centralised (two hospitals)
    for lr in (0.03, 0.1):
        for E in (1, 3):
            for seed in SEEDS:
                for m in ("local", "fedavg"):
                    jobs.append((f"v3/grid/dino/{m}/{cname(lr, E)}_s{seed}", f"--mode fl --model dino_frozen --method {m} --clients 2 --extra --cross_site --lr {lr} --local_epochs {E} --seed {seed}"))
                jobs.append((f"v3/grid/dino/central/{cname(lr, E)}_s{seed}", f"--mode central --model dino_frozen --extra --lr {lr} --local_epochs {E} --seed {seed}"))
    # 9. cross-site scoring: each hospital's model on the other hospital's test images and the untouched cohort
    for m in ("local", "fedavg", "fedbn", "fedper", "fedper_head", "fedrep", "ditto"):
        c = SEL[f"fenet5/S1/{m}"]
        for seed in SEEDS:
            jobs.append((f"v3/cross/S1/{m}/s{seed}", f"--mode fl --model fenet5 --method {m} --clients 2 --extra --cross_site {cfg_args(c)} --seed {seed}"))
    # 10. hospital identification from grey-scale and border-masked images
    for v in ("gray", "mask"):
        for seed in SEEDS:
            jobs.append((f"v3/siteid/{v}_s{seed}", f"--mode central --model fenet5 --target site --lr 0.03 --local_epochs 1 --{v} --seed {seed}"))
else:
    S3 = json.load(open(f"{K}/selected_v3A.json"))  # written by select_v3.py after phase A
    for s, sa in SCEN.items():
        for m, model in (("silobn", "fenet5"), ("fedavg_gn", "fenet5_gn")):
            c = S3[f"{s}/{m}"]
            meth = "fedavg" if m == "fedavg_gn" else m
            for seed in SEEDS:
                for f in range(1, 5):
                    jobs.append((f"v3/cv/{s}/{m}/s{seed}_f{f}", f"--mode fl --model {model} --method {meth} {sa} {cfg_args(c)} --seed {seed} --fold {f}"))
    for m in ("local", "fedavg", "fedbn", "fedper"):
        c = S3[f"shared/{m}"]
        for seed in SEEDS:
            for f in range(1, 5):
                jobs.append((f"v3/cv/shared/{m}/s{seed}_f{f}", f"--mode fl --model fenet5 --method {m} {SHARED} {cfg_args(c)} --seed {seed} --fold {f}"))

names = [j[0] for j in jobs]
assert len(names) == len(set(names))
open(f"{K}/jobs_s3{phase}_all.txt", "w").write("\n".join(f"{n}|{a}" for n, a in jobs) + "\n")
# DP jobs are slowest: spread every kind evenly by dealing round-robin
for i, a in enumerate(ACCS):
    open(f"{K}/jobs_s3{phase}_acc{a}.txt", "w").write("\n".join(f"{n}|{x}" for n, x in jobs[i::len(ACCS)]) + "\n")
print(phase, len(jobs), "jobs;", {a: len(jobs[i::len(ACCS)]) for i, a in enumerate(ACCS)})
