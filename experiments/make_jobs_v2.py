"""Job lists for the v2 protocol (PROTOCOL_v2.md). Writes experiments/jobs_v2_<stage>.txt.

stage1: the selection grids (Fenet5 sections 5, MobileNetV3-L section 6, S4 three hospitals,
        DP section 7.4, hospital identity section 7.3).
stage2: secondary analyses that use the configurations selected in stage 1 (needs selected_v2.json).
Each line: name|arguments for otofl2.py. A rough cost (relative GPU time) is appended as '#cost'
in a parallel file so that jobs can be balanced across machines.
"""
import json, os, sys, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [100, 101, 102, 103, 104]
SCEN = {"S1": "--clients 2", "S2": "--clients 10 --alpha 0.3", "S3": "--clients 10 --alpha 0"}
GRID = [(lr, E) for lr in (0.01, 0.03) for E in (1, 3)]


def job(name, args, cost):
    return (name, args, cost)


def stage1():
    J = []
    # ---- Fenet5 grids
    methods = {"local": [{}], "fedavg": [{}], "fedprox": [{"mu": m} for m in (0.01, 0.1, 1.0)], "scaffold": [{}],
               "scaffold_m": [{}], "fedbn": [{}], "otofl": [{"mu": 0.01, "lam": 9.0}], "fedper": [{}],
               "fedper_head": [{}], "fedrep": [{}], "ditto": [{"ditto_lam": l} for l in (0.1, 1.0)], "fedla": [{}]}
    for s in SEEDS:
        for lr, E in GRID:
            J.append(job(f"v2/fenet5/central/lr{lr}_E{E}_s{s}", f"--mode central --model fenet5 --lr {lr} --local_epochs {E} --seed {s} --extra", 1.0 * E))
            for sc, sa in SCEN.items():
                for m, extras in methods.items():
                    for ex in extras:
                        tag = "".join(f"_{k}{v}" for k, v in ex.items())
                        xa = "".join(f" --{k} {v}" for k, v in ex.items())
                        cost = (1.0 + (1.0 if m == "ditto" else 0) + (0.3 if m == "fedrep" else 0)) * E * (1.15 if sc != "S1" else 1.0)
                        extra = " --extra" if sc == "S1" else ""
                        J.append(job(f"v2/fenet5/{sc}/{m}/lr{lr}_E{E}{tag}_s{s}",
                                     f"--mode fl --model fenet5 --method {m} {sa} --lr {lr} --local_epochs {E} --seed {s}{xa}{extra}", cost))
    # ---- MobileNetV3-L, fully fine-tuned (pretrained)
    for s in SEEDS:
        for lr, E in [(lr, E) for lr in (0.003, 0.01) for E in (1, 3)]:
            J.append(job(f"v2/mnv3/central/lr{lr}_E{E}_s{s}", f"--mode central --model mobilenet_v3_large --lr {lr} --local_epochs {E} --seed {s} --extra", 2.5 * E))
            for sc, sa in SCEN.items():
                for m in ("local", "fedavg", "fedbn", "fedper"):
                    extra = " --extra" if sc == "S1" else ""
                    J.append(job(f"v2/mnv3/{sc}/{m}/lr{lr}_E{E}_s{s}",
                                 f"--mode fl --model mobilenet_v3_large --method {m} {sa} --lr {lr} --local_epochs {E} --seed {s}{extra}", 2.5 * E * (1.2 if sc != "S1" else 1)))
    # ---- S4: three hospitals (Chile, Turkey, KPJ), Fenet5
    for s in SEEDS:
        for lr, E in GRID:
            J.append(job(f"v2/fenet5/S4central/lr{lr}_E{E}_s{s}", f"--mode central --model fenet5 --sites chile,turkey,kpj --lr {lr} --local_epochs {E} --seed {s}", 1.4 * E))
            for m in ("local", "fedavg", "fedbn", "fedper"):
                J.append(job(f"v2/fenet5/S4/{m}/lr{lr}_E{E}_s{s}",
                             f"--mode fl --model fenet5 --method {m} --sites chile,turkey,kpj --clients 3 --lr {lr} --local_epochs {E} --seed {s}", 1.4 * E))
    # ---- DP: frozen MobileNetV3-L + head, DP-FedAvg and DP-local, S1
    for s in SEEDS:
        for eps in (0, 2, 4, 8):
            for lr in (0.05, 0.1, 0.2):
                for m in ("fedavg", "local"):
                    J.append(job(f"v2/dp/{m}/eps{eps}_lr{lr}_s{s}",
                                 f"--mode fl --model mnv3_frozen --method {m} --clients 2 --rounds 40 --local_epochs 1 --bs 128 --lr {lr} --dp_eps {eps} --seed {s}", 0.6 if eps else 0.3))
    # ---- hospital identity from images (centralised Fenet5, the main schedule)
    for s in SEEDS:
        for name, ck in (("all", ""), ("shared", " --classes_keep 0,1,3")):
            J.append(job(f"v2/siteid/{name}_s{s}", f"--mode central --model fenet5 --target site --lr 0.03 --local_epochs 1 --seed {s}{ck}", 1.0))
    return J


def stage2(sel):
    """sel: {"fenet5/S1/fedbn": {"lr":..,"E":..,"round":..}, ...} from select_v2.py"""
    J = []
    def cfg(key):
        # same 40-round schedule as in stage 1; the selected checkpoint is read at analysis time
        c = sel[key]; return f"--lr {c['lr']} --local_epochs {c['E']}" + "".join(f" --{k} {v}" for k, v in c.get("extra", {}).items())
    for s in SEEDS:
        # prior shift: other Dirichlet severities
        for a in (0.1, 1.0):
            for m in ("local", "fedavg", "fedbn", "fedper", "ditto"):
                J.append(job(f"v2s2/alpha{a}/{m}_s{s}", f"--mode fl --model fenet5 --method {m} --clients 10 --alpha {a} --seed {s} {cfg(f'fenet5/S2/{m}')}", 1.5))
        # shared classes, matched priors
        J.append(job(f"v2s2/shared/central_s{s}", f"--mode central --model fenet5 --classes_keep 0,1,3 --match_prior --seed {s} {cfg('fenet5/central')}", 1))
        for m in ("local", "fedavg", "fedbn", "fedper"):
            J.append(job(f"v2s2/shared/{m}_s{s}", f"--mode fl --model fenet5 --method {m} --clients 2 --classes_keep 0,1,3 --match_prior --seed {s} {cfg(f'fenet5/S1/{m}')}", 1))
        # grayscale and border mask
        for flag in ("gray", "mask"):
            J.append(job(f"v2s2/{flag}/central_s{s}", f"--mode central --model fenet5 --{flag} --seed {s} {cfg('fenet5/central')}", 1))
            for m in ("local", "fedbn", "fedper"):
                J.append(job(f"v2s2/{flag}/{m}_s{s}", f"--mode fl --model fenet5 --method {m} --clients 2 --{flag} --seed {s} {cfg(f'fenet5/S1/{m}')}", 1))
        # duplicate-threshold sensitivity (tau 0.967 and 0.93) for the main comparison
        for g in ("g_0.967", "g_0.93"):
            J.append(job(f"v2s2/{g}/central_s{s}", f"--mode central --model fenet5 --groups {g} --seed {s} {cfg('fenet5/central')}", 1))
            for m in ("local", "fedavg", "fedbn", "fedper"):
                J.append(job(f"v2s2/{g}/{m}_s{s}", f"--mode fl --model fenet5 --method {m} --clients 2 --groups {g} --seed {s} {cfg(f'fenet5/S1/{m}')}", 1))
    return J


if __name__ == "__main__":
    st = sys.argv[1]
    J = stage1() if st == "stage1" else stage2(json.load(open(sys.argv[2])))
    with open(f"{HERE}/jobs_v2_{st}.txt", "w") as f, open(f"{HERE}/jobs_v2_{st}.cost", "w") as g:
        for n, a, c in J:
            f.write(f"{n}|{a}\n"); g.write(f"{n}|{c}\n")
    print(st, len(J), "jobs, total cost", round(sum(c for _, _, c in J), 1))
