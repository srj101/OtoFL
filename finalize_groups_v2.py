"""Add the untouched-cohort flag to the curation output (PROTOCOL_v2.md section 2).

A Turkish-956 image is untouched when its hash distance to every 282-release image exceeds
10 bits and its DINOv2 cosine similarity to every 282-release image is below 0.95.

Usage: python finalize_groups_v2.py CURATE_DIR OUT_JSON
"""
import sys, json
from collections import Counter

D, OUT = sys.argv[1], sys.argv[2]
G = json.load(open(f"{D}/groups_v2.json"))
ov = {d["rel"]: d for d in json.load(open(f"{D}/overlap.json"))["turkey956_vs_turkey"]}
n_un = Counter()
for r in G["records"]:
    r["untouched"] = False
    if r["source"] == "turkey956":
        o = ov[r["rel"]]
        r["untouched"] = bool(o["min_hamming"] > G["hash_thr"] and o["max_cos"] < 0.95)
        n_un[(G["classes"][r["label"]], r["untouched"])] += 1
json.dump(G, open(OUT, "w"))
print("turkey956 (class, untouched):", sorted(n_un.items()), flush=True)
