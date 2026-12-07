"""Shortcut check with colour statistics only (PROTOCOL_v2 section 7.3).

Features per image: mean and standard deviation of hue, saturation and value, of R, G and B, and a
16-bin hue histogram (no spatial information). A standardised multinomial logistic regression is
trained on the v2 training split (seeds 100-104, conservative groups) and scored on the test split for
  (a) diagnosis, both sites pooled;  (b) diagnosis within each site;
  (c) hospital identity, all classes;  (d) hospital identity, shared classes (normal, earwax, COM).
Usage: python shortcut_color.py CACHEDIR OUTDIR
"""
import sys, os, json, argparse
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import otofl2

cache, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
X = torch.load(f"{cache}/images.pt").float() / 255.0  # N,3,224,224


def hsv(x):
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    mx, _ = x.max(1); mn, _ = x.min(1); d = mx - mn + 1e-8
    h = torch.where(mx == r, ((g - b) / d) % 6, torch.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    s = torch.where(mx > 0, d / (mx + 1e-8), torch.zeros_like(mx))
    return h, s, mx


feats = []
for i in range(0, len(X), 256):
    x = X[i:i + 256]
    h, s, v = hsv(x)
    f = [h.mean((1, 2)), h.std((1, 2)), s.mean((1, 2)), s.std((1, 2)), v.mean((1, 2)), v.std((1, 2))]
    f += [x[:, c].mean((1, 2)) for c in range(3)] + [x[:, c].std((1, 2)) for c in range(3)]
    hist = torch.stack([((h >= k / 16) & (h < (k + 1) / 16)).float().mean((1, 2)) for k in range(16)], 1)
    feats.append(torch.cat([torch.stack(f, 1), hist], 1))
Fe = torch.cat(feats).numpy()

res = {}
for seed in range(100, 105):
    a = argparse.Namespace(cache=cache, groups="g_0.95", sites="chile,turkey", classes_keep="", match_prior=False, target="label")
    _, y, site, grp, classes, src, _ = otofl2.load(a)
    tr, te = otofl2.split(y, site, grp, seed)
    r = {}
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
    m = clf().fit(Fe[tr], y[tr]); p = m.predict(Fe[te])
    r["dx_pooled_f1"] = f1_score(y[te], p, average="macro")
    for s in (0, 1):
        t = te[site[te] == s]
        r[f"dx_pooled_f1_site{s}"] = f1_score(y[t], m.predict(Fe[t]), average="macro", labels=np.unique(y[t]))
        trs = tr[site[tr] == s]
        ms = clf().fit(Fe[trs], y[trs])
        r[f"dx_within_f1_site{s}"] = f1_score(y[t], ms.predict(Fe[t]), average="macro", labels=np.unique(y[t]))
        r[f"dx_within_bacc_site{s}"] = balanced_accuracy_score(y[t], ms.predict(Fe[t]))
    for name, keep in (("all", np.ones(len(y), bool)), ("shared", np.isin(y, [0, 1, 3]))):
        a2, b2 = tr[keep[tr]], te[keep[te]]
        mh = clf().fit(Fe[a2], site[a2])
        r[f"site_auc_{name}"] = roc_auc_score(site[b2], mh.predict_proba(Fe[b2])[:, 1])
        r[f"site_bacc_{name}"] = balanced_accuracy_score(site[b2], mh.predict(Fe[b2]))
    res[seed] = {k: float(v) for k, v in r.items()}
    print(seed, res[seed], flush=True)
summ = {k: (float(np.mean([res[s][k] for s in res])), float(np.std([res[s][k] for s in res], ddof=1))) for k in res[100]}
json.dump(dict(per_seed=res, summary=summ, n_features=int(Fe.shape[1])), open(f"{out}/shortcut_color.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
