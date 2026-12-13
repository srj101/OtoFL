# OtoFL: a federated learning benchmark for otoscopy

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24165177.svg)](https://doi.org/10.5281/zenodo.24165177)

Code for the paper

> Md. Salim Reza Joy, Nusrat Faruqi. **When does federated learning help otoscopy? A retrospective benchmark of federated strategies and differential privacy across hospitals with different case mixes.** Manuscript under review, 2026.

OtoFL uses four public otoscopy collections from three hospitals in Chile, Turkey and Malaysia: two development sites (Chile, 880 images; Turkey, 262), an untouched Turkish cohort of 494 images and an unseen hospital (KPJ, 594 images). Near-duplicate video frames are grouped before any split. The benchmark compares federated strategies (FedAvg, FedProx, SCAFFOLD, FedLA, FedBN, AP-FedBN, SiloBN, FedPer, FedRep, Ditto, FedRS, FedAvg with group normalisation or AdaBN, FedAvgM, FedAvg with local fine-tuning) with local and centralised training, and adds example-level differential privacy (DP-SGD). Every number, table and figure in the paper is produced by the scripts in this repository.

## Round-five runs and re-analysis (v6)

After a fifth internal review we added 445 runs with the same validation-only rule: MobileNetV3-L over all 25 split-runs (S1 and S3: local, FedAvg, FedBN, FedPer; centralised) and the privacy analysis re-selected over learning rates up to 3.2. The re-analysis splits the S3 comparisons by source site, applies a test-time site label-prior correction, gives AOM predictive values over a range of prevalences and decision curves, adds the untouched-cohort earwax column, and recomputes the fold-0 exploratory table with the corrected repeated cross-validation test.

| File | Purpose |
|---|---|
| `experiments/mk_jobs_s6.py` | Writes the stage-6 job lists (`experiments/jobs_s6*_*.txt`). |
| `analyze_r5.py` | All round-five analyses; writes `tables/r5_*_rows.tex` and `figures/dca_aom_r5.pdf`. |
| `artifacts/ana_r5.json` | Analysis output used in the paper. |

All 445 stage-6 runs finished; their predictions are in `predictions/v6_stage6.tar.xz`. To rebuild, unpack every predictions archive so that `RESULTS/sN/merged/res` holds stage N, then:

```bash
mkdir -p RESULTS/s6/merged; tar -xJf predictions/v6_stage6.tar.xz -C RESULTS/s6/merged
python analyze_r5.py RESULTS PAPER_DIR
```

## Round-four references and re-analysis (v5)

After a fourth internal review we added 200 fold-0 runs, chosen with the same validation-only rule: a wider fine-tuning grid for FedAvg (19 settings) and centralised training fine-tuned at each site; FedAvgM with server momentum 0.5 or 0.9 and server learning rate 0.3 or 1; clipping-only privacy arms with learning rates up to 12.8; DP-SGD at ε = 8 with clipping norm 10; reruns that log, per class, the share of per-example gradients clipped; and KPJ-only and fine-tuned references at the unseen hospital. The re-analysis adds clean folds 1–4 (each repeat's fold-0 validation images removed), per-repeat paired tests, validated operating points with Wilson intervals, KPJ chance levels and the relabelling cross-tabulation.

| File | Purpose |
|---|---|
| `experiments/mk_jobs_s5.py` | Writes the stage-5 job lists (`experiments/jobs_s5*_*.txt`). |
| `select_v5.py` | Validation-only selection for the stage-5 grids, including fine-tuning variants. |
| `analyze_v5.py` | Clean-fold and per-repeat tests, operating points, KPJ analyses, clipping statistics and the stage-5 comparisons. |
| `tables_v5.py` | Writes the `tables/v5_*_rows.tex` files and updates the stage-4 reference and clipping tables. |
| `artifacts/selected_v5.json`, `artifacts/ana_v5.json` | Selections and analysis output used in the paper. |

All 200 stage-5 runs finished; their predictions are in `predictions/v5_stage5.tar.xz`. To rebuild (after the v4 steps below):

```bash
mkdir -p w5; tar -xJf predictions/v5_stage5.tar.xz -C w5
python select_v5.py w3/res w4/res w5/res selected_v5.json
python analyze_v5.py w1/res w3/res w4/res w5/res artifacts/selected_v2.json artifacts/selected_v3.json selected_v5.json artifacts/cache_index_v3.json ana5
python tables_v5.py ana5/ana_v5.json PAPER_DIR
```

## Review-stage references and corrected analysis (v4)

After a further internal review we added 225 runs, each chosen with the same validation-only rule: centralised training on folds 1–4 of every repeat (the bound on what pooling can add over 25 splits); FedAvg followed by one epoch of local fine-tuning (`--method fedavg_ft`); FedAvg with server momentum (`--method fedavgm`); FedAvg with five local epochs for 80 rounds; local and centralised training of the group-normalisation backbone; and DP clipping arms at clipping norms 0.1, 1 and 10 and without clipping, with learning rates up to 0.8. The corrected repeated cross-validation t-test now uses the observed test-to-training ratio (0.31) and is also applied to fold-0 comparisons over five seeds.

| File | Purpose |
|---|---|
| `experiments/mk_jobs_s4.py` | Writes the stage-4 job lists (`experiments/jobs_s4_*.txt`; `jobs_s4b_acc4.txt` holds the 14 jobs rerun after a time limit). |
| `select_v4.py` | Validation-only selection for the stage-4 grids. |
| `analyze_v4.py` | Observed-ratio corrected tests, folds 1–4 sensitivity, untouched-cohort group bootstrap, within-site AOM AUROC, 25-split operating thresholds with predictive values, relabelling check against the 956-image release, predicted-class shares under DP, stage-4 comparisons; also rewrites the v3 analysis with the observed ratio (`ana_v3_corrected.json`). |
| `tables_v4.py` | Writes the `tables/v4_*_rows.tex` files. |
| `artifacts/turkey956_links.json` | Links between development and 956-release Turkish images used for the relabelling check. |

All 225 stage-4 runs finished; their predictions are in `predictions/v4_stage4.tar.xz`. To rebuild:

```bash
mkdir -p w4; tar -xJf predictions/v4_stage4.tar.xz -C w4
python select_v4.py w3/res w4/res selected_v4.json
python analyze_v4.py w1/res w3/res w4/res artifacts/selected_v2.json artifacts/selected_v3.json selected_v4.json artifacts/cache_index_v3.json ana4
python tables_v4.py ana4/ana_v4.json PAPER_DIR artifacts/ana_v3.json
python tables_v3.py ana4/ana_v3_corrected.json artifacts/selected_v2.json artifacts/selected_v3.json PAPER_DIR
```

## Re-analysis with repeated cross-validation (v3)

After internal review, and before any further run, [`PROTOCOL_v3_addendum.md`](PROTOCOL_v3_addendum.md) (8 December 2026) extended the design to five repeats of grouped five-fold cross-validation (the v2 split of each seed is fold 0), replaced the inference by the corrected repeated cross-validation t-test with Holm adjustment, and added normalisation and label-skew controls, per-client DP noise and a clip-only arm.

| File | Purpose |
|---|---|
| `experiments/mk_jobs_s3.py` | Writes the stage-3 job lists (phase A: folds 1–4, control grids, DP, sensitivity; A2: FedRS, DINOv2, cross-site, site identification; B: folds 1–4 of the configurations selected in A). |
| `select_v3.py` | Validation-only selection for the stage-3 grids. |
| `analyze_v3.py` | Metrics over 25 splits, corrected t-test, Holm families, minimum detectable effects, calibration and AUROC. |
| `tables_v3.py` | Writes every v3 table row file of the paper (`tables/v3_*_rows.tex`). |

All 1,160 stage-3 runs finished. Their predictions are in `predictions/v3_stage3.tar.xz`; the selections, run arguments and analysis output are in `artifacts/` (`selected_v3.json`, `selected_v3_log.txt`, `runs_v3_stage3.txt`, `ana_v3.json`). To rebuild the v3 results without training:

```bash
mkdir -p w1 w3; for f in predictions/v2_*.tar.xz; do tar -xJf "$f" -C w1; done; tar -xJf predictions/v3_stage3.tar.xz -C w3
python select_v3.py w1/res w3/res selected_v3.json > selected_v3_log.txt
python analyze_v3.py w1/res w3/res artifacts/selected_v2.json selected_v3.json artifacts/cache_index_v3.json ana3
python tables_v3.py ana3/ana_v3.json artifacts/selected_v2.json selected_v3.json PAPER_DIR
```

## Revised analysis (v2)

The revised paper reports only v2 results, produced under the frozen protocol in [`PROTOCOL_v2.md`](PROTOCOL_v2.md) (7 December 2026, with its three departures). The v1 code below is kept unchanged so that the earlier, exploratory results remain reproducible.

| File | Purpose |
|---|---|
| `data_v2.py` | Downloads the two figshare collections, reads the two Kaggle collections, maps labels to five classes and builds the image cache. |
| `curate_v2.py` | Links images within each collection by perceptual hash (≤ 10 bits), DINOv2 cosine (τ = 0.967, 0.95, 0.93) or KPJ session prefix, forms groups and writes the audit montages and the Turkish overlap table. |
| `finalize_groups_v2.py` | Flags the untouched Turkish cohort (no hash or embedding link to the development release). |
| `otofl2.py` | All v2 training and evaluation: 13 methods, Fenet5 and MobileNetV3-L, scenarios S1–S4, DP-SGD (local and federated), validation checkpoints, resource accounting, untouched-cohort and KPJ evaluation, shortcut options. |
| `experiments/make_jobs_v2.py` | Writes the exact job lists (`experiments/jobs_v2_stage1.txt`, `jobs_v2_stage2.txt`). |
| `run_jobs2.py` | Runs a job list on all visible GPUs within a time budget; restartable. |
| `select_v2.py` | Chooses each configuration and checkpoint from validation predictions only and writes the selection log. |
| `shortcut_color.py` | Colour-statistics baseline for diagnosis and hospital identity. |
| `analyze_v2.py` | Metrics, two-level paired bootstrap, confirmatory family with Holm adjustment, external evaluation, thresholds, resources, DP summaries. |
| `tables_v2.py`, `curves_v2.py` | Write every table and figure of the revised paper. |
| `errors_v2.py` | Error analyses from the saved predictions: where missed AOM goes, and COM recall by KPJ sub-label. |
| `overlap_ext.py` | Tests a candidate public collection for copies of the four collections (hash and DINOv2 rule, all flip/rotation orientations). |

```bash
python data_v2.py fetch work                                   # figshare collections; put the Kaggle ones in work/data/turkey956 and work/data/kpj
python curate_v2.py work work/curate                           # groups, audit, overlap
python finalize_groups_v2.py work/curate work/groups_v2_final.json
python data_v2.py cache work work/groups_v2_final.json work/cache
python experiments/make_jobs_v2.py stage1
python run_jobs2.py work experiments/jobs_v2_stage1.txt s1     # 1,410 runs (we used six Kaggle T4x2 sessions)
python select_v2.py work/res selected_v2.json                  # validation only
python experiments/make_jobs_v2.py stage2 selected_v2.json
python run_jobs2.py work experiments/jobs_v2_stage2.txt s2     # 165 secondary runs
python shortcut_color.py work/cache work/res/color
python analyze_v2.py work/res work/res selected_v2.json work/cache/cache_index.json work/ana
python tables_v2.py work/ana/ana_v2.json PAPER_DIR
python curves_v2.py selected_v2.json selected_v2_log.csv PAPER_DIR
python errors_v2.py work/res selected_v2.json work/cache/cache_index.json work/ana PAPER_DIR
```

`run_jobs2.py` runs `WORKDIR/otofl2.py`, so copy the `*.py` files into `work/` first. The group files, the exact arguments of every run, the selection log and the analysis outputs are in [`artifacts/`](artifacts/README.md), and the predictions of every v2 run (with each seed's split manifest) are in `predictions/`, so the analysis can be re-run without training.

## Contents

| File | Purpose |
|---|---|
| `prep_data.py` | Builds the image index: harmonises labels to five classes, groups near-duplicate frames by perceptual hash (256-bit pHash, Hamming distance ≤ 10, within site) and caches the images. |
| `otofl.py` | All training: centralised, local and federated runs, the federated strategies, the Fenet5 backbone, fine-tuning and DP-SGD. Writes one JSON file per run with predictions and metrics. |
| `experiments/jobs.txt` | The exact arguments of every run in the paper (one line per run: `NAME\|ARGS`). |
| `experiments/run_jobs.py` | Runs the job list in parallel over the available GPUs; restartable. |
| `experiments/make_jobs.py` | Regenerates `jobs.txt` from the arguments stored in result files. |
| `analyze.py` | Aggregates all runs into metrics, paired bootstrap tests, LaTeX tables and figures. |
| `leak_analysis.py` | Duplicate leakage on the official, random and group-aware Site 1 splits. |
| `hash_sensitivity.py` | Sensitivity of duplicate detection to the Hamming threshold. |
| `embed.py`, `dupcheck.py`, `dup_effect.py` | Second, embedding-based duplicate detector (DINOv2 ViT-B/14, ResNet-50) and the accuracy on flagged vs. unflagged test images. |
| `extra_r3.py` | Longer-training comparisons restricted to unflagged test images, and per-class sensitivity at Site 2. |
| `post.py` | Dataset figure, corruption robustness and Grad-CAM on saved seed-0 models. |
| `sync_paper.py` | Copies generated tables and figures into the LaTeX manuscript and builds the significance table with Holm correction. |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Use Python 3.10 or newer and install PyTorch for your platform first. **scikit-learn must be 1.7.2**: newer releases change the output of `StratifiedGroupKFold` for a fixed seed, which changes the splits. Training runs on CUDA, Apple MPS or CPU (one Fenet5 federated run takes 3–5 minutes on an NVIDIA T4).

## Data

Both datasets are public. Download them into one working directory, for example `work/`:

```bash
mkdir -p work/data/chile work/data/turkey && cd work
curl -L -o datos.rar   https://ndownloader.figshare.com/files/21793293   # Site 1: Ear Imagery Database (Chile)
curl -L -o eardrum.zip https://ndownloader.figshare.com/files/26200970   # Site 2: eardrum dataset (Turkey)
(cd data/chile && unrar x -o+ ../../datos.rar)
(cd data/turkey && unzip -oq ../../eardrum.zip)
cd ..
```

- Site 1: Viscaino et al., Ear Imagery Database, <https://doi.org/10.6084/m9.figshare.11886630>
- Site 2: Başaran et al., eardrum dataset (Özel Van Akdamar Hospital), <https://doi.org/10.6084/m9.figshare.13648166>

Please cite the original dataset papers when you use the data. Otitis externa and tympanostomy-tube images are excluded automatically.

## Reproducing the paper

All commands below use a working directory `work/` that holds `data/`, and they write `cache/`, `res2/` (one JSON per run), `logs/` and `ana2/` (tables and figures) inside it.

**1. Build the index and image cache**

```bash
python prep_data.py work/data work/cache
```

This should report 1,142 images, 207 near-duplicate pairs and 978 groups.

**2. Run the experiments**

```bash
python experiments/run_jobs.py work --workers 4            # all 444 runs
python experiments/run_jobs.py work --filter fl/S1/         # or a subset, e.g. scenario S1
```

A single run, for example FedBN in the two-hospital scenario (S1) with seed 0:

```bash
python otofl.py --cache work/cache --out work/res2/fl/S1/fedbn_s0.json \
    --method fedbn --clients 2 --alpha 0 --rounds 40 --local_epochs 1 --seed 0
```

Scenarios: S1 `--clients 2 --alpha 0`; S2 `--clients 10 --alpha 0.3` (Dirichlet label skew); S3 `--clients 10 --alpha 0`. Methods: `fedavg`, `fedprox`, `scaffold`, `fedbn`, `otofl` (AP-FedBN), `silobn`, `fedper`, `local`; `--mode central` trains on pooled data, or on one site with `--train_site 0|1`. DP runs add `--dp_eps EPS` (with `--model mnv3_frozen`).

**3. Duplicate checks (optional, needed for the leakage tables)**

```bash
python embed.py work/cache work/emb.npz
python dupcheck.py work/cache work/emb.npz work/ana2/dupcheck.json
python dup_effect.py work
python leak_analysis.py work
python hash_sensitivity.py work/cache/index.json work/ana2/hash_sensitivity.json
python extra_r3.py work
```

**4. Tables, figures and statistics**

```bash
OTOFL_INDEX=work/cache/index.json python analyze.py work/res2 work/ana2
```

Robustness and Grad-CAM (`python post.py work work/post`) use seed-0 models saved by adding `--save_model work/models/NAME.pt` to the corresponding runs.

`work/ana2/summary.json` holds every metric and comparison; `work/ana2/tables/` and `work/ana2/figures/` hold the LaTeX rows and PDF figures used in the paper.

## Evaluation protocol in brief

- Splits are stratified by class and keep each near-duplicate group on one side; 20% of each site is held out for testing. The seed changes the split, the client partition and the initialisation.
- The main strategies, FedPer, fine-tuning, local training and the longer-training runs use eight seeds (0–7); centralised, tuned, ablation, scale, pretrained-backbone and DP runs use three (0–2).
- Comparisons use a two-level paired bootstrap (seeds, then near-duplicate groups within each site; 10,000 replicates) and Holm correction within a primary family of six pre-specified comparisons and an exploratory family. Three-seed comparisons are reported with seed-level paired t-intervals.
- No test image is used for model selection or early stopping; the model after the final round is reported.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`) and the archived software: Joy, M. S. R., & Faruqi, N. (2026). *OtoFL: a federated learning benchmark for otoscopy* (v2.0.0). Zenodo. The concept DOI [10.5281/zenodo.24165177](https://doi.org/10.5281/zenodo.24165177) resolves to the latest version; v1.0.0 is [10.5281/zenodo.24165178](https://doi.org/10.5281/zenodo.24165178).

## License

The code is released under the MIT licence (see `LICENSE`). Files derived from the KPJ images (split manifests and predictions that list KPJ file names, under `artifacts/` and `predictions/`) are released under CC BY-NC-SA 4.0, matching the source dataset. Files derived from the other three collections, whose releases state no licence, are provided for non-commercial research use. No image is redistributed; the datasets are distributed by their owners under their own terms.
