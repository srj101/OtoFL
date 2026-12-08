"""Does a candidate public collection contain copies of our four collections?

Every image of the candidate is compared with every image of Chile, Turkey-282, Turkish-956 and KPJ
(all folders, excluded labels included) with the rule used for our duplicate groups: a 256-bit
perceptual hash within 10 bits, or DINOv2 ViT-B/14 cosine similarity of at least 0.95. Because a
redistributed set may be flipped or rotated, the candidate image is also compared in its seven other
dihedral orientations (hash) and its horizontal mirror (embedding), and the best match is kept.
Near-copies within the candidate itself are counted the same way.

Usage: python overlap_ext.py WORKDIR CANDIDATE_ROOT OUT_DIR
Writes OUT_DIR/overlap_ext.json and OUT_DIR/overlap_ext_pairs.png (random linked pairs, for checking by eye).
"""
import sys, os, glob, json, random
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageOps
import imagehash
import torch, torch.nn.functional as F

W, CAND, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_v2 import fetch, roots

IMG = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
HASH_THR, TAU = 10, 0.95

fetch(W)
R = roots(W)
ours = []
for src, root in R.items():
    assert root, f"missing collection {src}"
    for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        if p.lower().endswith(IMG):
            ours.append(dict(source=src, folder=os.path.basename(os.path.dirname(p)), path=p))
cand = [dict(folder=os.path.basename(os.path.dirname(p)), path=p)
        for p in sorted(glob.glob(os.path.join(CAND, "**", "*"), recursive=True)) if p.lower().endswith(IMG)]
print("ours", Counter(r["source"] for r in ours), "candidate", Counter(r["folder"] for r in cand), flush=True)


def load(p):
    return Image.open(p).convert("RGB")


def ph(im):
    return imagehash.phash(im, hash_size=16).hash.flatten().astype(np.float32)


DIH = [lambda im: im, ImageOps.mirror, ImageOps.flip, lambda im: im.rotate(90, expand=True),
       lambda im: im.rotate(180), lambda im: im.rotate(270, expand=True),
       lambda im: ImageOps.mirror(im.rotate(90, expand=True)), lambda im: ImageOps.flip(im.rotate(90, expand=True))]

Ho = np.stack([ph(load(r["path"])) for r in ours])
Hc = np.zeros((len(DIH), len(cand), 256), np.float32)
for i, r in enumerate(cand):
    im = load(r["path"])
    for k, t in enumerate(DIH):
        Hc[k, i] = ph(t(im))


def ham(A, B):
    return 256 - (A @ B.T + (1 - A) @ (1 - B).T)


hmin = np.full(len(cand), 999.0); harg = np.zeros(len(cand), int)
for k in range(len(DIH)):
    D = ham(Hc[k], Ho); a = D.argmin(1); m = D[np.arange(len(cand)), a]
    better = m < hmin; hmin[better] = m[better]; harg[better] = a[better]

dev = "cuda" if torch.cuda.is_available() else "cpu"
dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").eval().to(dev)
M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def embed(items, mirror=False):
    out = []
    with torch.no_grad():
        for i in range(0, len(items), 32):
            ims = [load(r["path"]).resize((224, 224)) for r in items[i:i + 32]]
            if mirror:
                ims = [ImageOps.mirror(im) for im in ims]
            x = torch.from_numpy(np.stack([np.asarray(im) for im in ims])).permute(0, 3, 1, 2).float() / 255.0
            out.append(F.normalize(dino(((x - M) / S).to(dev)), dim=1).cpu())
            if i % 640 == 0:
                print("embed", i, len(items), flush=True)
    return torch.cat(out).numpy()


Eo = embed(ours); Ec = embed(cand); Ecm = embed(cand, mirror=True)
C = np.maximum(Ec @ Eo.T, Ecm @ Eo.T)
cmax = C.max(1); carg = C.argmax(1)
linked = (hmin <= HASH_THR) | (cmax >= TAU)
best = np.where(hmin <= HASH_THR, harg, carg)

# near-copies inside the candidate
Hw = ham(Hc[0], Hc[0]); Cw = Ec @ Ec.T
np.fill_diagonal(Hw, 999); np.fill_diagonal(Cw, -1)
L = (Hw <= HASH_THR) | (Cw >= TAU)
par = list(range(len(cand)))
def f(a):
    while par[a] != a:
        par[a] = par[par[a]]; a = par[a]
    return a
for a, b in zip(*np.nonzero(np.triu(L))):
    par[f(a)] = f(b)
roots_ = [f(i) for i in range(len(cand))]

res = dict(n_candidate=len(cand), n_ours=len(ours), ours_by_source=dict(Counter(r["source"] for r in ours)),
           linked_total=int(linked.sum()), linked_by_hash=int((hmin <= HASH_THR).sum()), linked_by_embedding_only=int(((hmin > HASH_THR) & (cmax >= TAU)).sum()),
           within_candidate_groups=len(set(roots_)), within_candidate_images_with_copy=int(L.any(1).sum()), per_class={})
for cls in sorted({r["folder"] for r in cand}):
    idx = [i for i, r in enumerate(cand) if r["folder"] == cls]
    lk = [i for i in idx if linked[i]]
    res["per_class"][cls] = dict(
        n=len(idx), linked=len(lk), unique_groups=len({roots_[i] for i in idx}),
        matched_source=dict(Counter(ours[best[i]]["source"] for i in lk)),
        matched_folder=dict(Counter(f'{ours[best[i]]["source"]}:{ours[best[i]]["folder"]}' for i in lk).most_common(8)),
        median_hamming=float(np.median(hmin[idx])), median_cos=float(np.median(cmax[idx])))
json.dump(res, open(f"{OUT}/overlap_ext.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)

# random linked pairs for a visual check
random.seed(0)
pick = random.sample([i for i in range(len(cand)) if linked[i]], min(24, int(linked.sum())))
if pick:
    T = 160; cols = 4; rows = (len(pick) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 2 * T + (cols - 1) * 12, rows * (T + 16)), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    for n, i in enumerate(pick):
        x = (n % cols) * (2 * T + 12); y = (n // cols) * (T + 16)
        sheet.paste(load(cand[i]["path"]).resize((T, T)), (x, y + 14)); sheet.paste(load(ours[best[i]]["path"]).resize((T, T)), (x + T, y + 14))
        d.text((x, y), f'{cand[i]["folder"][:14]} | {ours[best[i]]["source"]}:{ours[best[i]]["folder"][:12]} h{int(hmin[i])} c{cmax[i]:.3f}', fill=(0, 0, 0))
    sheet.save(f"{OUT}/overlap_ext_pairs.png")
print("DONE", flush=True)
