"""OtoFL v2: the revised, validation-selected protocol (see PROTOCOL_v2.md).

Differences from otofl.py (v1, kept unchanged for reproducibility):
  * conservative duplicate groups (hash <= 10 bits OR DINOv2 cosine >= 0.95), new seeds;
  * 20% of each client's (or site's) training groups held out for validation; predictions on
    validation and test data are stored at fixed checkpoints, and configurations and checkpoints are
    chosen on validation data only, by select_v2.py;
  * more methods: Ditto, FedRep, FedPer (head only), logit-adjusted FedAvg, SCAFFOLD with a corrected
    momentum control variate, DP-SGD for local training;
  * resource accounting (image exposures, optimizer steps, bytes up/down, trainable/local parameters);
  * optional shortcut analyses (grayscale input, circular border mask, hospital-identity target,
    shared-class subset with matched class priors);
  * evaluation of two-hospital models on an untouched Turkish cohort and on an unseen hospital (KPJ).

Usage: python otofl2.py --cache DIR --out FILE.json --mode {central,fl} --method M [options]
"""
import argparse, json, math, os, time, copy
import numpy as np
import warnings; warnings.filterwarnings("ignore")
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from otofl import augment, build, is_norm_key, DEV, MEAN, STD

RES = 160
OPT = argparse.Namespace(gray=False, mask=False)
_MASK = {}


def to_input(xb_uint8, train, gen=None):
    x = xb_uint8.to(DEV, non_blocking=True).float() / 255.0
    if x.shape[-1] != RES:
        x = F.interpolate(x, size=(RES, RES), mode="bilinear", antialias=True, align_corners=False)
    if OPT.gray:  # luminance only, replicated to three channels
        g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = g.expand(-1, 3, -1, -1).contiguous()
    if train:
        x = augment(x, gen)
    if OPT.mask:  # same inscribed circular field of view for every image
        if RES not in _MASK:
            yy, xx = torch.meshgrid(torch.arange(RES), torch.arange(RES), indexing="ij")
            c = (RES - 1) / 2
            _MASK[RES] = (((yy - c) ** 2 + (xx - c) ** 2) <= (RES / 2) ** 2).float().to(DEV).view(1, 1, RES, RES)
        x = x * _MASK[RES]
    return (x - MEAN.to(DEV)) / STD.to(DEV)


@torch.no_grad()
def predict(model, X, ids, bs=128):
    model.eval()
    out = []
    for i in range(0, len(ids), bs):
        out.append(F.softmax(model(to_input(X[ids[i:i + bs]], False)), 1).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 1))


def r4(a):
    return np.round(np.asarray(a, dtype=float), 4).tolist()

# ----------------------------------------------------------------- data


def load(args):
    idx = json.load(open(os.path.join(args.cache, "index.json")))
    X = torch.load(os.path.join(args.cache, "images.pt"))
    recs = idx["records"]
    classes = idx["classes"]
    src = np.array([r["source"] for r in recs])
    y = np.array([r["label"] for r in recs])
    grp = np.array([f'{r["source"]}:{r[args.groups]}' for r in recs])
    sites = args.sites.split(",")
    site = np.array([sites.index(s) if s in sites else -1 for s in src])
    untouched = np.array([bool(r.get("untouched", False)) for r in recs])
    keep = site >= 0
    if args.classes_keep:
        kc = [int(c) for c in args.classes_keep.split(",")]
        keep &= np.isin(y, kc)
    if args.match_prior:  # shared-class analysis: subsample site 0 so its class shares match site 1
        rng = np.random.default_rng(12345)
        cls = np.unique(y[keep & (site == 1)])
        n1 = np.array([((site == 1) & keep & (y == c)).sum() for c in cls], dtype=float); p1 = n1 / n1.sum()
        n0 = np.array([((site == 0) & keep & (y == c)).sum() for c in cls], dtype=float)
        tot = math.floor(min(n0 / p1))
        for c, p in zip(cls, p1):
            ids = np.where((site == 0) & keep & (y == c))[0]
            drop = rng.permutation(ids)[int(round(tot * p)):]
            keep[drop] = False
    site = np.where(keep, site, -1)
    if args.target == "site":
        y = np.where(site >= 0, site, y)
        classes = sites
    return X, y, site, grp, classes, src, untouched


def split(y, site, grp, seed, test_frac=0.2, fold=0):
    """Group-aware, stratified train/test split done separately per site (development data only).
    fold f takes the f-th of the 1/test_frac folds, so folds 0-4 of one seed form a complete 5-fold
    cross-validation (fold 0 is the split used in the original five-seed runs)."""
    tr, te = [], []
    for s in sorted(set(site[site >= 0].tolist())):
        ids = np.where(site == s)[0]
        sgkf = StratifiedGroupKFold(n_splits=int(round(1 / test_frac)), shuffle=True, random_state=seed)
        a, b = list(sgkf.split(ids, y[ids], grp[ids]))[fold]
        tr += list(ids[a]); te += list(ids[b])
    tr, te = np.array(tr), np.array(te)
    assert not (set(grp[tr]) & set(grp[te])), "group leakage"
    return tr, te


def holdout(ids, grp, y, frac, seed):
    """Hold out about `frac` of the groups of `ids` (stratified by class when possible) for validation."""
    ids = np.asarray(ids)
    gs = np.unique(grp[ids])
    if frac <= 0 or len(gs) < 5:
        return ids, ids[:0]
    k = max(2, int(round(1 / frac)))
    try:
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        a, b = next(iter(sgkf.split(ids, y[ids], grp[ids])))
    except ValueError:
        rng = np.random.default_rng(seed); rng.shuffle(gs)
        vg = set(gs[:max(1, int(round(frac * len(gs))))].tolist())
        m = np.array([g in vg for g in grp[ids]]); a, b = np.where(~m)[0], np.where(m)[0]
    return ids[a], ids[b]


def partition(tr, te, y, site, n_clients, alpha, seed, n_cls):
    """As in v1: clients belong to one site; class c split over a site's clients with Dirichlet(alpha)
    shares (None -> IID); test images split with the same shares."""
    rng = np.random.default_rng(seed)
    S = sorted(set(site[tr].tolist()))
    n_site = [int((site[tr] == s).sum()) for s in S]
    if n_clients == len(S):
        per_site = [1] * len(S)
    else:
        assert len(S) == 2
        k0 = min(max(int(round(n_clients * n_site[0] / sum(n_site))), 1), n_clients - 1)
        per_site = [k0, n_clients - k0]
    ctr = [[] for _ in range(n_clients)]; cte = [[] for _ in range(n_clients)]; csite = []
    off = 0
    for s, ns in zip(S, per_site):
        ks = list(range(off, off + ns)); off += ns
        csite += [s] * ns
        for c in range(n_cls):
            q = np.ones(ns) / ns if alpha is None else rng.dirichlet(alpha * np.ones(ns))
            for pool, out in ((tr, ctr), (te, cte)):
                ids = pool[(site[pool] == s) & (y[pool] == c)].copy(); rng.shuffle(ids)
                cuts = (np.cumsum(q)[:-1] * len(ids)).astype(int)
                for k, part in zip(ks, np.split(ids, cuts)):
                    out[k] += list(part)
    for k in range(n_clients):
        if len(ctr[k]) < 8:
            donor = max(range(n_clients), key=lambda j: len(ctr[j]) if csite[j] == csite[k] else -1)
            ctr[k] += ctr[donor][:8]; ctr[donor] = ctr[donor][8:]
    return [np.array(c, dtype=int) for c in ctr], [np.array(c, dtype=int) for c in cte], csite

# ----------------------------------------------------------------- local training


class Counter:
    def __init__(self):
        self.steps = 0; self.exposures = 0
        self.clip = None  # DP-SGD per-example gradient statistics (filled by dp_epochs)


def run_epochs(model, X, y, ids, epochs, lr, bs, gen, cnt, prox=None, scaffold=None, mom=0.9, wd=5e-4,
               prox_mask=None, train_mask=None, logit_adj=None, logit_scale=None):
    """Local SGD. prox=(mu, reference params); scaffold=(c_global, c_local);
    prox_mask: False = no proximal pull for that parameter; train_mask: False = parameter frozen;
    logit_adj: per-class offsets added to the logits in the training loss (logit adjustment)."""
    model.train()
    params = list(model.parameters())
    opt = torch.optim.SGD([p for p in params if p.requires_grad], lr=lr, momentum=mom, weight_decay=wd)
    yt = torch.as_tensor(y)
    rs = np.random.default_rng(int(torch.randint(0, 2**31, (1,), generator=gen, device=gen.device).item()))
    steps = 0
    for _ in range(epochs):
        perm = ids[rs.permutation(len(ids))]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            xb = to_input(X[b], True, gen); yb = yt[b].to(DEV)
            out = model(xb)
            if logit_adj is not None:
                out = out + logit_adj
            if logit_scale is not None:  # FedRS: logits of classes the client has never seen are scaled down
                out = out * logit_scale
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True); loss.backward()
            for j, p in enumerate(params):
                if p.grad is None:
                    continue
                if train_mask is not None and not train_mask[j]:
                    p.grad = None; continue
                if prox is not None and (prox_mask is None or prox_mask[j]):
                    p.grad.add_(p.detach() - prox[1][j], alpha=prox[0])
                if scaffold is not None:
                    p.grad.add_(scaffold[0][j] - scaffold[1][j])
            opt.step(); steps += 1; cnt.steps += 1; cnt.exposures += len(b)
    return steps

# ----------------------------------------------------------------- DP-SGD (Poisson sampling, per-example clipping)


def dp_epochs(model, X, y, ids, steps, lr, q, clip, sigma, gen, cnt):
    from torch.func import functional_call, vmap, grad
    model.train()
    params = {k: v.detach() for k, v in model.named_parameters() if v.requires_grad}
    buffers = {k: v.detach() for k, v in model.named_buffers()}
    buffers.update({k: v.detach() for k, v in model.named_parameters() if not v.requires_grad})
    yt = torch.as_tensor(y)

    def loss_fn(p, b, xi, yi):
        return F.cross_entropy(functional_call(model, (p, b), (xi.unsqueeze(0),)), yi.unsqueeze(0))
    psg = vmap(grad(loss_fn), in_dims=(None, None, 0, 0), randomness="different")
    mom = {k: torch.zeros_like(v) for k, v in params.items()}
    rng = np.random.default_rng(int(gen.initial_seed()) + 7 + cnt.steps)
    expected = q * len(ids)
    for _ in range(steps):
        b = ids[rng.random(len(ids)) < q]
        acc = {k: torch.zeros_like(v) for k, v in params.items()}
        for i in range(0, len(b), 32):
            bb = b[i:i + 32]
            g = psg(params, buffers, to_input(X[bb], True, gen), yt[bb].to(DEV))
            norms = torch.sqrt(sum((gi.reshape(len(bb), -1) ** 2).sum(1) for gi in g.values()))
            scale = (clip / (norms + 1e-6)).clamp(max=1.0)
            _clip_stats(cnt, norms, yt[bb].numpy(), clip)
            for k in acc:
                acc[k] += (g[k] * scale.view(-1, *[1] * (g[k].dim() - 1))).sum(0)
        new = {}
        for k, v in params.items():
            noisy = (acc[k] + torch.randn_like(v) * sigma * clip) / expected + 5e-4 * v
            mom[k] = 0.9 * mom[k] + noisy
            new[k] = v - lr * mom[k]
        params = new
        cnt.steps += 1; cnt.exposures += len(b)
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in params:
                p.copy_(params[k])


CLIP_REF = (0.1, 1.0, 10.0)


def _clip_stats(cnt, norms, yb, clip):
    """Cumulative per-class counts of examples, their gradient norms and how many exceed the clipping
    norm in use and the reference norms 0.1, 1 and 10."""
    n_cls = int(max(int(yb.max()) + 1, 5))
    if cnt.clip is None:
        cnt.clip = dict(clip=float(clip), ref=list(CLIP_REF), n=[0] * n_cls, norm_sum=[0.0] * n_cls,
                        clipped=[0] * n_cls, over_ref=[[0] * n_cls for _ in CLIP_REF])
    c = cnt.clip; nv = norms.detach().float().cpu().numpy()
    for cls in np.unique(yb):
        m = yb == cls; i = int(cls)
        c["n"][i] += int(m.sum()); c["norm_sum"][i] += float(nv[m].sum())
        c["clipped"][i] += int((nv[m] > clip).sum())
        for j, r in enumerate(CLIP_REF):
            c["over_ref"][j][i] += int((nv[m] > r).sum())


def dp_calibrate(eps, delta, q, steps):
    from opacus.accountants.utils import get_noise_multiplier
    return float(get_noise_multiplier(target_epsilon=eps, target_delta=delta, sample_rate=q, steps=steps, accountant="rdp"))


def dp_spent(sigma, q, steps, delta):
    from opacus.accountants import RDPAccountant
    acc = RDPAccountant(); acc.history = [(sigma, q, steps)]
    return float(acc.get_epsilon(delta))

# ----------------------------------------------------------------- helpers


def head_keys(model):
    sd = model.state_dict()
    pre = "head." if any(k.startswith("head.") for k in sd) else "classifier."
    return {k for k in sd if k.startswith(pre)}


def with_state(model, upd):
    m = copy.deepcopy(model)
    if upd:
        sd = m.state_dict(); sd.update(upd); m.load_state_dict(sd)
    return m


def average_states(states, w=None):
    w = np.ones(len(states)) / len(states) if w is None else np.asarray(w) / np.sum(w)
    out = {}
    for k in states[0]:
        out[k] = sum(float(wi) * s[k] for wi, s in zip(w, states)) if states[0][k].dtype.is_floating_point else states[0][k]
    return out


@torch.no_grad()
def adabn(model, X, ids, bs=64):
    """Re-estimate batch-norm running statistics on unlabelled images (no labels, no gradient)."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns or not len(ids):
        return model
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    model.train()
    for i in range(0, len(ids), bs):
        b = ids[i:i + bs]
        if len(b) > 1:
            model(to_input(X[b], False))
    model.eval()
    return model


class keep_rng:
    """Extra analyses run inside this block leave the global torch RNG (dropout) as they found it, so the
    main training trajectory is the same with or without them."""
    def __enter__(self):
        self.cpu = torch.get_rng_state(); self.cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    def __exit__(self, *a):
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)


def kpj_split(y, grp, ids, seed):
    """50/50 split of an external collection into an adaptation half and a test half, by group."""
    sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    a, b = next(iter(sgkf.split(ids, y[ids], grp[ids])))
    return ids[a], ids[b]

# ----------------------------------------------------------------- experiment


def run(args):
    X, y, site, grp, classes, src, untouched = load(args)
    n_cls = len(classes)
    tr, te = split(y, site, grp, args.seed, fold=args.fold)
    nsite = len(set(site[site >= 0].tolist()))
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=DEV).manual_seed(args.seed)
    cnt = Counter()
    if args.mode == "central":
        K = 1; ctr = [tr]; cte = [te]; csite = [-1]
    else:
        K = args.clients
        ctr, cte, csite = partition(tr, te, y, site, K, None if args.alpha <= 0 else args.alpha, args.seed, n_cls)
    # validation groups held out from every client's (or the pooled) training data
    cval = []
    for k in range(K):
        if args.mode == "central":  # per site, so both sites are represented
            a, b = [], []
            for s in range(nsite):
                aa, bb = holdout(ctr[0][site[ctr[0]] == s], grp, y, args.val_frac, args.seed + 101 + s)
                a += list(aa); b += list(bb)
            ctr[0], v = np.array(a, dtype=int), np.array(b, dtype=int)
        else:
            ctr[k], v = holdout(ctr[k], grp, y, args.val_frac, args.seed + 101 + k)
        cval.append(v)
    site_test = {s: te[site[te] == s] for s in range(nsite)}
    gmodel = build(args.model, n_cls).to(DEV)
    names = [k for k, _ in gmodel.named_parameters()]
    trainable = [p.requires_grad for p in gmodel.parameters()]
    M = args.method
    norm_keys = is_norm_key(gmodel)
    hk = head_keys(gmodel)
    local_keys = set()
    if M in ("fedbn", "otofl", "fedper", "fedrep"):
        local_keys |= norm_keys
    if M in ("fedper", "fedper_head", "fedrep"):
        local_keys |= hk
    if M == "silobn":  # SiloBN: BN running statistics stay local, BN affine parameters are averaged
        local_keys |= {k for k in norm_keys if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    if args.mode == "central" or M == "local":
        local_keys = set(gmodel.state_dict())  # nothing shared
    shared_keys = [k for k in gmodel.state_dict() if k not in local_keys]
    frozen_buf = {k for k, v in gmodel.named_parameters() if not v.requires_grad}
    shared_numel = sum(v.numel() for k, v in gmodel.state_dict().items()
                       if k in shared_keys and v.dtype.is_floating_point and k not in frozen_buf
                       and not (args.model.endswith("_frozen") and k.startswith("features.")))
    n_trainable = int(sum(p.numel() for p in gmodel.parameters() if p.requires_grad))
    n_local = int(sum(v.numel() for k, v in gmodel.state_dict().items() if k in local_keys and v.dtype.is_floating_point
                      and not (args.model.endswith("_frozen") and k.startswith("features."))))
    # client label priors (for logit adjustment and the AP-FedBN skew)
    prior = [np.bincount(y[c], minlength=n_cls) / max(len(c), 1) for c in ctr]
    p_glob = np.bincount(y[np.concatenate(ctr)], minlength=n_cls) / sum(len(c) for c in ctr)
    H = np.array([0.5 * np.abs(p - p_glob).sum() for p in prior])
    mu_k = np.zeros(K)
    if M == "fedprox":
        mu_k[:] = args.mu
    if M == "otofl":
        mu_k = args.mu * (1 + args.lam * H)
    # per-client state
    gstate = copy.deepcopy(gmodel.state_dict())
    client_local = [{k: v.clone() for k, v in gstate.items() if k in local_keys} for _ in range(K)]
    personal = [copy.deepcopy(gmodel) for _ in range(K)] if M == "ditto" else None
    scaf = M in ("scaffold", "scaffold_m")
    c_glob = [torch.zeros_like(p) for p in gmodel.parameters()] if scaf else None
    c_loc = [[torch.zeros_like(p) for p in gmodel.parameters()] for _ in range(K)] if scaf else None
    mom = 0.0 if M == "scaffold" else 0.9
    wd = 0.0 if M == "scaffold" else 5e-4
    # differential privacy
    sigma, eps_spent = None, None
    use_dp = args.dp_eps > 0 or args.dp_clip_only
    if args.dp_clip_only:  # per-example clipping with no noise (control: isolates the effect of clipping)
        sigma = [0.0] * K
        print("DP clip only (sigma 0)", flush=True)
    elif args.dp_eps > 0:
        qs = [min(1.0, args.bs / len(c)) for c in ctr]
        steps_k = [args.rounds * args.local_epochs * int(math.ceil(1 / q)) for q in qs]
        sig = [dp_calibrate(args.dp_eps, args.dp_delta, q, s) for q, s in zip(qs, steps_k)]
        # federated: one sigma that keeps every client within budget; local: each client calibrated alone
        # federated: one sigma that keeps every client within budget (--dp_sigma max, default) or each
        # client's own calibrated sigma (--dp_sigma own); local: each client calibrated alone
        common = M != "local" and args.mode != "central" and args.dp_sigma == "max"
        sigma = [max(sig)] * K if common else sig
        eps_spent = [dp_spent(sigma[k], qs[k], steps_k[k], args.dp_delta) for k in range(K)]
        print("DP sigma", sigma, "eps", eps_spent, flush=True)
    bytes_up = bytes_down = 0
    ckpts = []
    vel = {}  # FedAvgM server velocity (float parameters only; batch-norm statistics are averaged plainly)
    param_names = {k for k, _ in gmodel.named_parameters()}

    ft_cache = {}
    FT = M in ("fedavg_ft", "central_ft")
    ft_grid = [(int(a), float(b), c) for a, b, c in (v.split(":") for v in args.ft_grid.split(",") if v)]
    is_head_p = [n in hk for n in names]

    def ft_units():
        """(train, val, test, base model) per fine-tuning unit: a client (fedavg_ft) or a site of the pooled data (central_ft)."""
        if M == "central_ft":
            return [(ctr[0][site[ctr[0]] == s], cval[0][site[cval[0]] == s], cte[0][site[cte[0]] == s], gmodel)
                    for s in range(nsite)]
        return [(ctr[k], cval[k], cte[k], None) for k in range(K)]

    def finetune(k, E, lr, mode, tag):
        """Copy of unit k's starting model fine-tuned on the unit's own training images (own generator; not counted as training)."""
        tr_k, _, _, base = ft_units()[k]
        m = copy.deepcopy(base) if base is not None else with_state(gmodel, client_local[k])
        g2 = torch.Generator(device=DEV).manual_seed(args.seed * 1000 + tag)
        tm = [h and t for h, t in zip(is_head_p, trainable)] if mode == "head" else None
        pk = np.bincount(y[tr_k], minlength=n_cls)
        ls = torch.tensor(np.where(pk > 0, 1.0, args.rs_alpha), dtype=torch.float32, device=DEV) if mode == "rs" else None
        run_epochs(m, X, y, tr_k, E, lr, args.bs, g2, Counter(), train_mask=tm, logit_scale=ls)
        return m

    def client_model(k):
        if FT:  # main fine-tuned model of unit k (FedAvg client k, or site k of the pooled model)
            if k not in ft_cache:
                ft_cache[k] = finetune(k, args.ft_epochs, args.ft_lr, "full", 17 * k + len(ckpts))
            return ft_cache[k]
        if M == "ditto":
            return personal[k]
        if args.mode == "central":
            return gmodel
        if M == "fedavg_adabn":  # global FedAvg model with BN statistics re-estimated on client k's training images
            return adabn(with_state(gmodel, client_local[k]), X, ctr[k])
        return with_state(gmodel, client_local[k])

    def checkpoint(r):
        ft_cache.clear()
        rec = dict(round=r + 1, exposures=cnt.exposures, steps=cnt.steps)
        pv, lv, sv, pt, ids_t = [], [], [], [], []
        units = ft_units() if FT else [(None, cval[k], cte[k], None) for k in range(K)]
        for k, (_, v_k, t_k, _) in enumerate(units):
            m = client_model(k)
            if len(v_k):
                pv.append(predict(m, X, v_k)); lv.append(v_k)
            if len(t_k):
                pt.append(predict(m, X, t_k)); ids_t.append(t_k)
        if FT and ft_grid:  # extra fine-tuning variants, same image order as the main predictions
          with keep_rng():
            rec["ft_var"] = {}
            for vi, (E, lr_f, mode) in enumerate(ft_grid):
                d = dict(val_probs=[], test_probs=[])
                for k, (_, v_k, t_k, _) in enumerate(units):
                    m = finetune(k, E, lr_f, mode, 100003 + 997 * vi + 17 * k + len(ckpts))
                    if len(v_k):
                        d["val_probs"] += r4(predict(m, X, v_k))
                    if len(t_k):
                        d["test_probs"] += r4(predict(m, X, t_k))
                    if args.cross_site and M == "fedavg_ft":
                        o = te[site[te] != csite[k]]
                        d[f"cross_site{k}"] = r4(predict(m, X, o))
                    del m
                rec["ft_var"][f"{E}:{lr_f}:{mode}"] = d
        if cnt.clip is not None:
            rec["clip_stats"] = copy.deepcopy(cnt.clip)
        rec["val_ids"] = np.concatenate(lv).tolist() if lv else []
        rec["val_probs"] = r4(np.concatenate(pv)) if pv else []
        rec["test_ids"] = np.concatenate(ids_t).tolist()
        rec["test_probs"] = r4(np.concatenate(pt))
        if K > nsite and args.mode != "central":  # common site-level test set: each client's model on all of its site's test images
            rec["site_probs"] = [r4(predict(client_model(k), X, site_test[csite[k]])) for k in range(K)]
        if args.extra and (args.mode == "central" or K == nsite):
            rec["extra"] = extra_eval(client_model)
        ckpts.append(rec)
        vf = ""
        if pv:  # only validation performance is printed during training
            from sklearn.metrics import f1_score
            vf = f" valF1 {f1_score(y[np.concatenate(lv)], np.concatenate(pv).argmax(1), average='macro'):.4f}"
        print(f"round {r+1}{vf}", flush=True)

    def extra_eval(client_model):
        """Two-site models only: untouched Turkish cohort and unseen hospital (KPJ)."""
        out = {}
        sites = args.sites.split(",")
        t_site = sites.index("turkey") if "turkey" in sites else None
        U = np.where(untouched)[0]
        if len(U) and t_site is not None:
            k_t = (t_site if M == "central_ft" else 0) if args.mode == "central" else csite.index(t_site)
            out["untouched_ids"] = U.tolist()
            out["untouched"] = r4(predict(client_model(k_t), X, U))
            if args.cross_site and args.mode != "central":
                for k in range(K):
                    if k != k_t:
                        out[f"untouched_site{k}"] = r4(predict(client_model(k), X, U))
        if args.cross_site and args.mode != "central":
            for k in range(K):
                o = te[site[te] != csite[k]]
                out[f"cross_site{k}_ids"] = o.tolist()
                out[f"cross_site{k}"] = r4(predict(client_model(k), X, o))
        if "kpj" not in sites and (src == "kpj").any():
            kid = np.where((src == "kpj") & np.isin(y, [0, 2, 3]))[0]
            ka, kt = kpj_split(y, grp, kid, args.seed)
            out["kpj_test_ids"] = kt.tolist()
            ms = [gmodel] if M == "central_ft" else [client_model(k) for k in range(K)]
            for k, m in enumerate(ms):
                out[f"kpj_site{k}"] = r4(predict(m, X, kt))
            out["kpj_adapt_n"] = np.bincount(y[ka], minlength=n_cls).tolist()
            base = ms[0] if K == 1 else with_state(gmodel, average_states([m.state_dict() for m in ms]))
            if M == "local":  # averaging independent models is meaningless: adapt the Turkish-site model
                base = copy.deepcopy(ms[csite.index(t_site)] if t_site is not None else ms[0])
            base = adabn(copy.deepcopy(base), X, ka)
            out["kpj_adabn"] = r4(predict(base, X, kt))
            ft = copy.deepcopy(base)
            c2 = Counter()
            run_epochs(ft, X, y, ka, 5, 0.005, args.bs, gen, c2)
            out["kpj_ft"] = r4(predict(ft, X, kt))
            g3 = torch.Generator(device=DEV).manual_seed(args.seed * 1000 + 777 + len(ckpts))  # extras never touch `gen`
            rng_box = keep_rng(); rng_box.__enter__()
            if args.kpj_all and M == "local":  # every site's local model, same AdaBN + fine-tuning recipe
                for k, m in enumerate(ms):
                    b_k = adabn(copy.deepcopy(m), X, ka)
                    out[f"kpj_adabn_site{k}"] = r4(predict(b_k, X, kt))
                    run_epochs(b_k, X, y, ka, 5, 0.005, args.bs, g3, Counter())
                    out[f"kpj_ft_site{k}"] = r4(predict(b_k, X, kt))
            if args.kpj_ref and len(ckpts) == len(t_ck) - 1:  # KPJ-only references (final checkpoint only)
                out["kpj_ref"] = {}
                for nm in ("fenet5", "mobilenet_v3_large"):
                    for E in (5, 30):
                        torch.manual_seed(args.seed + 4242)
                        ref = build(nm, n_cls).to(DEV)
                        run_epochs(ref, X, y, ka, E, 0.005, args.bs, g3, Counter())
                        out["kpj_ref"][f"{nm}_E{E}"] = r4(predict(ref, X, kt))
                        del ref
            rng_box.__exit__()
        return out

    t_ck = set(range(args.ckpt_every - 1, args.rounds, args.ckpt_every)) | {args.rounds - 1}
    for r in range(args.rounds):
        lr = 0.5 * args.lr * (1 + math.cos(math.pi * r / args.rounds))  # cosine schedule indexed by round
        if args.mode == "central" or M == "local":
            for k in range(K):
                m = gmodel if args.mode == "central" else None
                if m is None:
                    m = with_state(gmodel, client_local[k])
                if use_dp:
                    q = min(1.0, args.bs / len(ctr[k]))
                    dp_epochs(m, X, y, ctr[k], args.local_epochs * int(math.ceil(1 / q)), lr, q, args.dp_clip, sigma[k], gen, cnt)
                else:
                    run_epochs(m, X, y, ctr[k], args.local_epochs, lr, args.bs, gen, cnt)
                if args.mode != "central":
                    client_local[k] = {kk: v.clone() for kk, v in m.state_dict().items()}
            if r in t_ck:
                checkpoint(r)
            continue
        states, weights, dcs = [], [], []
        gparams = [p.detach().clone() for p in gmodel.parameters()]
        for k in range(K):
            m = with_state(gmodel, client_local[k])
            prox = (float(mu_k[k]), gparams) if mu_k[k] > 0 else None
            la = None
            if M == "fedla":
                la = torch.tensor(args.la_tau * np.log(prior[k] + 1e-4), dtype=torch.float32, device=DEV)
            ls = None
            if M == "fedrs":
                ls = torch.tensor(np.where(prior[k] > 0, 1.0, args.rs_alpha), dtype=torch.float32, device=DEV)
            if use_dp:
                q = min(1.0, args.bs / len(ctr[k]))
                dp_epochs(m, X, y, ctr[k], args.local_epochs * int(math.ceil(1 / q)), lr, q, args.dp_clip, sigma[k], gen, cnt)
            elif scaf:
                steps = run_epochs(m, X, y, ctr[k], args.local_epochs, lr, args.bs, gen, cnt, scaffold=(c_glob, c_loc[k]), mom=mom, wd=wd)
                eff = max(steps, 1) * lr / (1 - mom)  # with momentum the effective step is lr/(1-beta)
                newc = [cl - cg + (g0 - p.detach()) / eff for p, g0, cg, cl in zip(m.parameters(), gparams, c_glob, c_loc[k])]
                dcs.append([a - b for a, b in zip(newc, c_loc[k])]); c_loc[k] = newc
            elif M == "fedrep":  # head first (body frozen), then body (head frozen)
                is_head = [n in hk for n in names]
                run_epochs(m, X, y, ctr[k], 1, lr, args.bs, gen, cnt, train_mask=[h and t for h, t in zip(is_head, trainable)])
                run_epochs(m, X, y, ctr[k], args.local_epochs, lr, args.bs, gen, cnt, train_mask=[(not h) and t for h, t in zip(is_head, trainable)])
            else:
                run_epochs(m, X, y, ctr[k], args.local_epochs, lr, args.bs, gen, cnt, prox=prox, logit_adj=la, logit_scale=ls)
            if M == "ditto":  # personal model, pulled towards the current global model
                run_epochs(personal[k], X, y, ctr[k], args.local_epochs, lr, args.bs, gen, cnt, prox=(args.ditto_lam, gparams))
            sd = m.state_dict()
            client_local[k] = {kk: sd[kk].clone() for kk in client_local[k]}
            states.append(sd); weights.append(len(ctr[k]))
            mult = 2 if scaf else 1
            bytes_up += mult * shared_numel * 4; bytes_down += mult * shared_numel * 4
        new = average_states(states, weights)
        if M == "fedavgm":  # server momentum, server learning rate 1 (Hsu et al., 2019)
            for kk in shared_keys:
                if kk in param_names:
                    d = gstate[kk] - new[kk]
                    vel[kk] = args.server_mom * vel.get(kk, torch.zeros_like(d)) + d
                    new[kk] = gstate[kk] - args.server_lr * vel[kk]
        for kk in local_keys:
            new[kk] = gstate[kk]
        gmodel.load_state_dict(new); gstate = new
        if scaf:
            for i in range(len(c_glob)):
                c_glob[i] = c_glob[i] + sum(d[i] for d in dcs) / K
        if r in t_ck:
            checkpoint(r)
    res = dict(ckpts=ckpts, labels_all=y.tolist(), sites_all=site.tolist(), classes=classes,
               client_site=[int(s) for s in csite], client_ntrain=[int(len(c)) for c in ctr],
               client_nval=[int(len(c)) for c in cval], client_ntest=[int(len(c)) for c in cte],
               client_classes=[np.bincount(y[c], minlength=n_cls).tolist() for c in ctr],
               site_test_ids={str(s): v.tolist() for s, v in site_test.items()}, H=H.tolist(), mu_k=mu_k.tolist(),
               sigma=sigma, eps_spent=eps_spent,
               resources=dict(exposures=cnt.exposures, steps=cnt.steps, bytes_up=bytes_up, bytes_down=bytes_down,
                              shared_params=int(shared_numel), local_params=n_local, trainable_params=n_trainable,
                              total_params=int(sum(p.numel() for p in gmodel.parameters())),
                              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                              peak_mem_MB=(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="fl", choices=["fl", "central"]); ap.add_argument("--model", default="fenet5")
    ap.add_argument("--method", default="fedavg"); ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--clients", type=int, default=2); ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--rounds", type=int, default=40); ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.02); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--mu", type=float, default=0.01); ap.add_argument("--lam", type=float, default=9.0)
    ap.add_argument("--ditto_lam", type=float, default=0.1); ap.add_argument("--la_tau", type=float, default=1.0)
    ap.add_argument("--dp_eps", type=float, default=0.0); ap.add_argument("--dp_delta", type=float, default=1e-4)
    ap.add_argument("--dp_clip", type=float, default=1.0)
    ap.add_argument("--dp_sigma", default="max", choices=["max", "own"]); ap.add_argument("--dp_clip_only", action="store_true")
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--rs_alpha", type=float, default=0.5)
    ap.add_argument("--groups", default="g_0.95"); ap.add_argument("--sites", default="chile,turkey")
    ap.add_argument("--classes_keep", default=""); ap.add_argument("--match_prior", action="store_true")
    ap.add_argument("--target", default="label", choices=["label", "site"])
    ap.add_argument("--gray", action="store_true"); ap.add_argument("--mask", action="store_true")
    ap.add_argument("--val_frac", type=float, default=0.2); ap.add_argument("--ckpt_every", type=int, default=10)
    ap.add_argument("--extra", action="store_true"); ap.add_argument("--cross_site", action="store_true")
    ap.add_argument("--ft_epochs", type=int, default=1); ap.add_argument("--ft_lr", type=float, default=0.001)
    ap.add_argument("--server_mom", type=float, default=0.9); ap.add_argument("--server_lr", type=float, default=1.0)
    ap.add_argument("--ft_grid", default="", help="extra fine-tuning variants E:lr:mode[,...], mode full|head|rs")
    ap.add_argument("--kpj_all", action="store_true", help="also adapt every local model (not only the Turkish one) to KPJ")
    ap.add_argument("--kpj_ref", action="store_true", help="KPJ-only references: Fenet5 from scratch and ImageNet MobileNetV3-L")
    args = ap.parse_args()
    OPT.gray, OPT.mask = args.gray, args.mask
    t0 = time.time()
    res = run(args)
    res["args"] = vars(args); res["time_s"] = time.time() - t0
    import sklearn; res["versions"] = dict(torch=torch.__version__, sklearn=sklearn.__version__, numpy=np.__version__)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"))
    print("done", args.out, f"{res['time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
