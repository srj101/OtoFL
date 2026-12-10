# v2 and v3 artifacts

Everything needed to re-run the v2 analysis without training. All files were written by the scripts in the repository root.

| File | Contents |
|---|---|
| `image_index_v2.json` | One record per image of the four collections: source, relative path, five-class label, source label, size, group ids at the hash rule and at τ = 0.967, 0.95 and 0.93, and whether the image belongs to the untouched Turkish cohort. Pass it to `analyze_v2.py` and `errors_v2.py` as the cache index. |
| `groups_v2_final.json` | The duplicate groups used for splitting, as written by `finalize_groups_v2.py`. |
| `runs_v2_stage1.txt`, `runs_v2_stage2.txt` | The exact arguments of all 1,410 main-stage and 165 secondary runs (`NAME\|ARGS`, one run per line). |
| `selected_v2.json`, `selected_v2_log.csv` | The configuration and checkpoint chosen for every method and scenario from validation predictions only, and the mean validation macro-F1 of every candidate. |
| `ana_v2.json` | All metrics and statistical comparisons reported in the paper (`analyze_v2.py`). |
| `errors_v2.json` | Error analyses: missed AOM and COM recall by KPJ sub-label (`errors_v2.py`). |
| `runs_v3_stage3.txt` | The relative path and exact arguments of all 1,160 stage-3 (addendum) runs, one per line. |
| `selected_v3.json`, `selected_v3_log.txt` | Validation-only selections of the addendum (controls, FedRS, DINOv2, shared-class task, DP arms, 80 rounds, extended grid) and the score of every candidate. |
| `ana_v3.json` | All 25-split and addendum metrics and comparisons (`analyze_v3.py`). |
| `cache_index_v3.json` | The image index used by `analyze_v3.py`. |
| `overlap_ext.json` | The copy test of the 3,000-image Kaggle otoscopy set against the four collections (`overlap_ext.py`). |

The predictions of every run are in `../predictions/` (`tar -xJf FILE` gives `res/...`, one JSON per run). Each JSON holds the run's arguments, the image ids and class probabilities on validation, test, untouched and KPJ images at every saved checkpoint, the per-site test ids (the split manifest of that seed), and measured computation and communication.

```bash
for f in predictions/*.tar.xz; do tar -xJf "$f" -C work; done
python analyze_v2.py work/res work/res artifacts/selected_v2.json artifacts/image_index_v2.json work/ana
```
