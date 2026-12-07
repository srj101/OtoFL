"""Data curation for the revised OtoFL protocol (v2).

Builds one index over four public otoscopy collections and writes the duplicate
groups that every v2 split uses:

  chile      Ear Imagery Database (figshare 11886630), Clinical Hospital, Univ. of Chile
  turkey     282-image eardrum release (figshare 13648166), Ozel Van Akdamar Hospital
  turkey956  956-image release from the same hospital (Kaggle erdalbasaran/eardrum-dataset-otitis-media)
  kpj        OtitisMediaKPJ, KPJ Healthcare specialist hospitals, Malaysia (Kaggle, CC BY-NC-SA 4.0)

For every collection it links two images when their 256-bit perceptual hashes differ by
<= 10 bits, or when their DINOv2 ViT-B/14 embeddings have cosine similarity >= tau
(tau in 0.967, 0.95, 0.93), or (KPJ only) when their file names carry the same case number.
Linked images form groups by union-find; groups never cross collections.

It also audits the overlap between the two Turkish releases, and saves image pairs
linked only by the embedding for visual audit.

Usage: python curate_v2.py WORKDIR OUTDIR
"""
import sys, os, re, json, glob, math
import numpy as np
from PIL import Image
import imagehash
import torch, torch.nn.functional as F

W, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
RES = 224
HASH_THR = 10
TAUS = [0.967, 0.95, 0.93]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_v2 import collect, load_images, fetch, CLASSES

fetch(W)
recs = collect(W)
assert {r["source"] for r in recs} == {"chile", "turkey", "turkey956", "kpj"}, "a collection is missing"
print("folders seen:", sorted({(r["source"], r["src_label"]) for r in recs}), flush=True)
N = len(recs)
imgs = load_images(recs)
H = np.zeros((N, 256), dtype=bool)
for i, r in enumerate(recs):
    H[i] = imagehash.phash(Image.open(r["path"]).convert("RGB"), hash_size=16).hash.flatten()
X = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous()

# ------------------------------------------------------------------ embeddings
dev = "cuda" if torch.cuda.is_available() else "cpu"
M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev); S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)


def embed(model):
    model.eval().to(dev); outs = []
    with torch.no_grad():
        for i in range(0, N, 64):
            x = X[i:i + 64].to(dev).float() / 255.0
            outs.append(F.normalize(model((x - M) / S).flatten(1), dim=1).cpu())
    return torch.cat(outs).numpy().astype(np.float32)


dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
E = embed(dino)
import torchvision.models as tv
rn = tv.resnet50(weights="IMAGENET1K_V2"); rn.fc = torch.nn.Identity()
E_rn = embed(rn)
np.savez_compressed(f"{OUT}/embeddings.npz", dinov2=E, resnet50=E_rn)

src = np.array([r["source"] for r in recs]); lab = np.array([r["label"] for r in recs])


def hamming(a_idx, b_idx):
    A = H[a_idx].astype(np.uint8); B = H[b_idx].astype(np.uint8)
    return (A[:, None, :] != B[None, :, :]).sum(-1)


# ------------------------------------------------------------------ groups
def union_groups(idx, links):
    par = {i: i for i in idx}
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in links:
        par[f(a)] = f(b)
    return {i: f(i) for i in idx}


groups = {f"g_hash": {}, **{f"g_{t}": {} for t in TAUS}}
pair_stats = {}
audit_pairs = []
for s in ["chile", "turkey", "turkey956", "kpj"]:
    idx = np.where(src == s)[0]
    D = hamming(idx, idx)
    C = E[idx] @ E[idx].T
    iu = np.triu_indices(len(idx), 1)
    hash_link = D[iu] <= HASH_THR
    case_link = np.zeros_like(hash_link)
    if s == "kpj":
        cases = np.array([recs[i]["case"] for i in idx])
        case_link = (cases[iu[0]] == cases[iu[1]]) & (cases[iu[0]] != None)
    base = hash_link | case_link
    lk = [(int(idx[a]), int(idx[b])) for a, b, m in zip(iu[0], iu[1], base) if m]
    g = union_groups(idx.tolist(), lk)
    groups["g_hash"].update(g)
    st = dict(n=len(idx), hash_pairs=int(hash_link.sum()), case_pairs=int(case_link.sum()),
              hash_cross_label=int((lab[idx[iu[0]]] != lab[idx[iu[1]]])[hash_link].sum()),
              groups_hash=len(set(g.values())))
    # cosine percentile of hash-linked pairs (the v1 rule)
    if hash_link.any():
        st["cos_p5_hash_pairs"] = float(np.percentile(C[iu][hash_link], 5))
    for t in TAUS:
        emb_link = C[iu] >= t
        m = base | emb_link
        lk = [(int(idx[a]), int(idx[b])) for a, b, mm in zip(iu[0], iu[1], m) if mm]
        g = union_groups(idx.tolist(), lk)
        groups[f"g_{t}"].update(g)
        sz = np.bincount(np.unique(list(g.values()), return_inverse=True)[1])
        st[f"tau{t}"] = dict(emb_pairs=int(emb_link.sum()), emb_only_pairs=int((emb_link & ~base).sum()),
                             cross_label_pairs=int((lab[idx[iu[0]]] != lab[idx[iu[1]]])[emb_link].sum()),
                             groups=len(set(g.values())), largest_group=int(sz.max()), singletons=int((sz == 1).sum()))
    pair_stats[s] = st
    # pairs linked only by the embedding, for visual audit (random, stratified by cosine bin)
    rng = np.random.default_rng(0)
    only = (~base)
    for lo, hi in [(0.93, 0.95), (0.95, 0.967), (0.967, 1.01)]:
        cand = np.where(only & (C[iu] >= lo) & (C[iu] < hi))[0]
        for j in rng.choice(cand, min(12, len(cand)), replace=False) if len(cand) else []:
            a, b = int(idx[iu[0][j]]), int(idx[iu[1][j]])
            audit_pairs.append(dict(source=s, a=recs[a]["rel"], b=recs[b]["rel"], cos=float(C[iu][j]),
                                    hamming=int(D[iu][j]), label_a=CLASSES[lab[a]], label_b=CLASSES[lab[b]], bin=f"[{lo},{hi})", ia=a, ib=b))
print(json.dumps(pair_stats, indent=1), flush=True)

# ------------------------------------------------------------------ overlap audits between collections
def cross(sa, sb):
    a = np.where(src == sa)[0]; b = np.where(src == sb)[0]
    D = hamming(a, b); C = E[a] @ E[b].T
    jh = D.argmin(1); jc = C.argmax(1)
    out = []
    for k, i in enumerate(a):
        out.append(dict(rel=recs[i]["rel"], label=CLASSES[lab[i]], min_hamming=int(D[k, jh[k]]), nn_hash=recs[b[jh[k]]]["rel"],
                        nn_hash_label=CLASSES[lab[b[jh[k]]]], max_cos=float(C[k, jc[k]]), nn_cos=recs[b[jc[k]]]["rel"],
                        nn_cos_label=CLASSES[lab[b[jc[k]]]]))
    return out


overlap = {"turkey956_vs_turkey": cross("turkey956", "turkey"), "kpj_vs_turkey956": cross("kpj", "turkey956"),
           "kpj_vs_chile": cross("kpj", "chile"), "turkey_vs_chile": cross("turkey", "chile")}
for k, v in overlap.items():
    mh = np.array([d["min_hamming"] for d in v]); mc = np.array([d["max_cos"] for d in v])
    print(k, "n", len(v), "hash<=10:", int((mh <= HASH_THR).sum()), "cos>=0.95:", int((mc >= 0.95).sum()),
          "cos>=0.967:", int((mc >= 0.967).sum()), flush=True)

# ------------------------------------------------------------------ audit montage
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for s in ["chile", "turkey956", "kpj", "turkey"]:
        P = [p for p in audit_pairs if p["source"] == s]
        if not P:
            continue
        n = len(P); fig, ax = plt.subplots(n, 2, figsize=(4, 2 * n))
        ax = np.atleast_2d(ax)
        for k, p in enumerate(P):
            for c, key in enumerate(("ia", "ib")):
                ax[k, c].imshow(imgs[p[key]]); ax[k, c].axis("off")
            ax[k, 0].set_title(f"{p['bin']} cos={p['cos']:.3f} ham={p['hamming']}", fontsize=6, loc="left")
            ax[k, 1].set_title(f"{p['label_a']} / {p['label_b']}", fontsize=6, loc="left")
        plt.tight_layout(); plt.savefig(f"{OUT}/audit_{s}.png", dpi=110); plt.close()
except Exception as e:
    print("montage failed", e)

# ------------------------------------------------------------------ write
index = []
for i, r in enumerate(recs):
    d = {k: r[k] for k in ("source", "rel", "label", "src_label", "case", "w", "h")}
    for gk, g in groups.items():
        d[gk] = int(g[i])
    index.append(d)
json.dump(dict(classes=CLASSES, records=index, pair_stats=pair_stats, hash_thr=HASH_THR, taus=TAUS),
          open(f"{OUT}/groups_v2.json", "w"))
json.dump(overlap, open(f"{OUT}/overlap.json", "w"))
json.dump([{k: v for k, v in p.items() if k not in ("ia", "ib")} for p in audit_pairs], open(f"{OUT}/audit_pairs.json", "w"), indent=1)
from collections import Counter
print(Counter((r["source"], CLASSES[r["label"]]) for r in recs))
print("done", N)
