"""Shared data access for OtoFL v2: downloads, label maps, record enumeration and the image cache.

    python data_v2.py fetch WORKDIR                  # download the two figshare collections
    python data_v2.py cache WORKDIR groups_v2_final.json CACHEDIR   # build the training cache

The Kaggle-hosted collections (Turkish 956-image release, OtitisMediaKPJ) are read from
/kaggle/input (or from WORKDIR/data/turkey956 and WORKDIR/data/kpj when run elsewhere).
"""
import os, re, sys, glob, json, subprocess
import numpy as np

CLASSES = ["Normal", "Earwax", "AOM", "COM", "Myringosclerosis"]
RES = 224
IMG = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
FIGSHARE = {"chile": ("21793293", "datos.rar"),
            "turkey": ("26200970", "eardrum.zip")}
FIGSHARE_URLS = ["https://api.figshare.com/v2/file/download/{}", "https://ndownloader.figshare.com/files/{}"]
MAGIC = {".rar": b"Rar!", ".zip": b"PK"}
MAP_CHILE = {"normal": "Normal", "earwax plug": "Earwax", "chronic otitis media": "COM", "myringosclerosis": "Myringosclerosis"}
MAP_TURKEY = {"normal": "Normal", "earwax": "Earwax", "aom": "AOM", "csom": "COM", "miringoskleroz": "Myringosclerosis"}


def map_t956(folder):
    f = folder.lower()
    if f.startswith("normal"): return "Normal"
    if f.startswith("aom"): return "AOM"
    if f.startswith("csom") or "chronic" in f: return "COM"
    if f.startswith("earwax") or "cerumen" in f: return "Earwax"
    if "tympanos" in f or "myring" in f or "miring" in f: return "Myringosclerosis"
    return None  # otitis externa, ventilation tube, foreign body, pseudo-membranes


def map_kpj(folder):
    f = folder.lower()
    if "cholesteatoma" in f and "without" not in f: return None   # COM with cholesteatoma
    if "effusion" in f or f.strip() == "ome": return None          # otitis media with effusion
    if "acute" in f or f.strip() == "aom": return "AOM"
    if "chronic" in f or f.strip() in ("caom", "ciom"): return "COM"
    if "normal" in f: return "Normal"
    return None


def kpj_case(p):
    m = re.match(r"(?:processed_)?([0-9]+)", os.path.basename(p).lower())
    return m.group(1) if m else None


def fetch(W):
    os.makedirs(f"{W}/data/chile", exist_ok=True); os.makedirs(f"{W}/data/turkey", exist_ok=True)
    for name, (fid, fn) in FIGSHARE.items():
        magic = MAGIC[os.path.splitext(fn)[1]]
        for url in FIGSHARE_URLS:  # the official API first; the public link as a fallback
            if os.path.exists(f"{W}/{fn}") and open(f"{W}/{fn}", "rb").read(4).startswith(magic):
                break
            subprocess.run(["curl", "-sL", "-o", f"{W}/{fn}", url.format(fid)], check=False)
        if not open(f"{W}/{fn}", "rb").read(4).startswith(magic):
            raise SystemExit(f"could not download {fn} from figshare")
    if not glob.glob(f"{W}/data/chile/**/*.png", recursive=True) and not glob.glob(f"{W}/data/chile/**/*.jpg", recursive=True):
        try:
            subprocess.run(f"cd {W}/data/chile && unrar x -o+ -inul {W}/datos.rar", shell=True, check=True)
        except Exception:
            import rarfile; rarfile.RarFile(f"{W}/datos.rar").extractall(f"{W}/data/chile")
    subprocess.run(f"cd {W}/data/turkey && unzip -oq {W}/eardrum.zip", shell=True, check=True)


def roots(W):
    t = glob.glob("/kaggle/input/**/eardrumDs", recursive=True) or glob.glob(f"{W}/data/turkey956/**/eardrumDs", recursive=True)
    k = sorted({os.path.dirname(os.path.dirname(p)) for p in
                glob.glob("/kaggle/input/**/Acute otitis media/*", recursive=True) + glob.glob(f"{W}/data/kpj/**/Acute otitis media/*", recursive=True)})
    return dict(chile=f"{W}/data/chile", turkey=f"{W}/data/turkey", turkey956=t[0] if t else None, kpj=k[0] if k else None)


def collect(W):
    """Deterministic list of records over the four collections."""
    R = roots(W)
    spec = [("chile", lambda f: MAP_CHILE.get(f.lower()), lambda p: None),
            ("turkey", lambda f: MAP_TURKEY.get(f.lower()), lambda p: None),
            ("turkey956", map_t956, lambda p: None),
            ("kpj", map_kpj, kpj_case)]
    recs = []
    for source, mapper, case in spec:
        root = R[source]
        if root is None:
            print("missing collection", source, flush=True); continue
        n0 = len(recs)
        for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if not p.lower().endswith(IMG):
                continue
            folder = os.path.basename(os.path.dirname(p))
            lab = mapper(folder)
            if lab is None:
                continue
            recs.append(dict(source=source, rel=os.path.relpath(p, root), path=p, label=CLASSES.index(lab),
                             src_label=folder, case=case(p)))
        print(source, len(recs) - n0, "images", flush=True)
    return recs


def load_images(recs):
    from PIL import Image
    imgs = np.zeros((len(recs), RES, RES, 3), dtype=np.uint8)
    for i, r in enumerate(recs):
        im = Image.open(r["path"]).convert("RGB")
        r["w"], r["h"] = int(im.size[0]), int(im.size[1])
        imgs[i] = np.asarray(im.resize((RES, RES), Image.BICUBIC))
    return imgs


def cache(W, groups_file, out):
    import torch
    G = json.load(open(groups_file))
    gmap = {f'{g["source"]}/{g["rel"]}': g for g in G["records"]}
    recs = collect(W)
    keep = [r for r in recs if f'{r["source"]}/{r["rel"]}' in gmap]
    miss = len(recs) - len(keep)
    assert miss == 0, f"{miss} images have no group entry"
    imgs = load_images(keep)
    for r in keep:
        g = gmap[f'{r["source"]}/{r["rel"]}']
        for k, v in g.items():
            if k.startswith("g_") or k == "untouched":
                r[k] = v
        assert r["label"] == g["label"], "label mismatch"
    os.makedirs(out, exist_ok=True)
    torch.save(torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous(), os.path.join(out, "images.pt"))
    json.dump(dict(classes=CLASSES, records=[{k: v for k, v in r.items() if k != "path"} for r in keep]),
              open(os.path.join(out, "index.json"), "w"))
    from collections import Counter
    print("cache", len(keep), Counter((r["source"], CLASSES[r["label"]]) for r in keep), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2])
    elif sys.argv[1] == "cache":
        cache(sys.argv[2], sys.argv[3], sys.argv[4])
