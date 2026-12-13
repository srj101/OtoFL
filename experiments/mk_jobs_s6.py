"""Stage-6 jobs (round-5 review): DP learning-rate grid extension for the noisy arms; pre-trained MobileNetV3-L on all 25 splits.
Usage: python mk_jobs_s6.py OUTDIR"""
import sys, os
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SEEDS = range(100, 105)
DP = "--mode fl --model mnv3_frozen --clients 2 --rounds 40 --local_epochs 1 --bs 128"
dp, mn = [], []
for lr in ("0.4", "0.8", "1.6", "3.2"):  # old grid stopped at 0.2 (selected at the edge)
    for eps in ("0", "2", "4", "8"):
        for m, extra in (("local", ""), ("fedavg", ""), ("fedavg_own", " --dp_sigma own")):
            if eps == "0" and m == "fedavg_own":
                continue
            meth = "fedavg" if m == "fedavg_own" else m
            for s in SEEDS:
                dp.append(f"v6/dp/{m}/eps{eps}_lr{lr}_s{s}|{DP} --method {meth} --lr {lr} --dp_eps {eps}{extra} --seed {s}")
MN = "--model mobilenet_v3_large --lr 0.01 --local_epochs 3"
ARMS = {"S1/local": "--mode fl --method local --clients 2 --extra", "S1/fedavg": "--mode fl --method fedavg --clients 2 --extra",
        "S1/fedbn": "--mode fl --method fedbn --clients 2 --extra", "S1/fedper": "--mode fl --method fedper --clients 2 --extra",
        "central": "--mode central --extra", "S3/local": "--mode fl --method local --clients 10 --alpha 0",
        "S3/fedavg": "--mode fl --method fedavg --clients 10 --alpha 0", "S3/fedbn": "--mode fl --method fedbn --clients 10 --alpha 0",
        "S3/fedper": "--mode fl --method fedper --clients 10 --alpha 0"}
for f in range(5):
    for s in SEEDS:
        for arm, a in ARMS.items():
            mn.append(f"v6/mnv3cv/{arm}/s{s}_f{f}|{a} {MN} --seed {s} --fold {f}")
open(f"{OUT}/jobs_s6_dp.txt", "w").write("\n".join(dp) + "\n")
open(f"{OUT}/jobs_s6_mn.txt", "w").write("\n".join(mn) + "\n")
for i, acc in enumerate((6, 4, 7, 2)):  # round-robin so every account gets all arms
    open(f"{OUT}/jobs_s6_mn_acc{acc}.txt", "w").write("\n".join(mn[i::4]) + "\n")
for i, acc in enumerate((1, 3)):
    open(f"{OUT}/jobs_s6_dp_acc{acc}.txt", "w").write("\n".join(dp[i::2]) + "\n")
print(len(dp), "dp jobs;", len(mn), "mobilenet jobs")
