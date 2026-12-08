# OtoFL revised protocol (v2)

Frozen on 2026-12-07, before any v2 model was trained. Every v2 result in the paper follows this
document; departures are listed at the end with their date and reason.

## 1. Data

| Role | Collection | Use |
|---|---|---|
| Development, Site 1 | Ear Imagery Database, Chile (880 images) | training, validation, test |
| Development, Site 2 | 282-image release, Özel Van Akdamar Hospital, Turkey (262 used) | training, validation, test |
| Untouched cohort | 956-image release from the same Turkish hospital, images with no link to any 282-release image | test only, once, with frozen configurations |
| Unseen hospital | OtitisMediaKPJ, KPJ Healthcare specialist hospitals, Malaysia (normal, AOM, COM) | (a) external test of two-site models; (b) third site in the three-hospital scenario S4 |

Label maps: Chile and Turkey as in v1. Turkish 956: normal, AOM, CSOM -> COM, earwax, tympanosclerosis
-> myringosclerosis; otitis externa, ventilation tubes, foreign bodies and pseudo-membranes excluded.
KPJ: AOM; chronic active otitis media without cholesteatoma and chronic inactive otitis media -> COM;
normal; COM with cholesteatoma and otitis media with effusion excluded.

## 2. Duplicate groups

Within each collection, two images are linked if their 256-bit perceptual hashes differ by at most
10 bits, or their DINOv2 ViT-B/14 embeddings have cosine similarity >= 0.95, or (KPJ only) their file
names carry the same case number. Connected images form one group. **Primary threshold: 0.95**
(fixed now; 0.967, the v1 flagging threshold, and 0.93 are sensitivity analyses). The untouched cohort
is the set of Turkish-956 images whose hash distance to every 282-release image exceeds 10 bits and
whose cosine similarity to every 282-release image is below 0.95.

## 3. Splits

New seeds 100-104 (five seeds; v1 used 0-7). Per site, 20% of groups go to test (stratified group
k-fold, as in v1). Within each client's training data (each site's, for centralised training),
20% of groups are held out for validation. Test images are never used for any choice. Split
manifests are written for every seed.

## 4. Selection rule

For each backbone x scenario x method, the configuration and the checkpoint (round 10, 20, 30 or 40)
are chosen together to maximise the mean, over the five seeds, of the pooled validation macro-F1.
Ties go to the cheaper option (fewer local epochs, earlier checkpoint, lower learning rate).
The selection is done by `select_v2.py`, which reads only validation predictions, and its log is
released. Test, untouched-cohort and KPJ predictions of the selected checkpoint are then read once.

## 5. Grids (Fenet5, from scratch)

* All methods: learning rate {0.01, 0.03} x local epochs per round {1, 3}; 40 rounds; cosine
  schedule indexed by round. Local and centralised training use the same grid (40 or 120 epochs).
* FedProx: additionally mu in {0.01, 0.1, 1}.
* Ditto: additionally lambda in {0.1, 1}.
* SCAFFOLD: plain SGD (original), and with momentum 0.9 and a control variate divided by the
  effective step lr/(1 - 0.9) (`scaffold_m`).
* Methods: centralised, local, FedAvg, FedProx, SCAFFOLD, SCAFFOLD-m, FedBN, AP-FedBN (lambda = 9,
  as pre-specified in v1), FedPer (local normalisation + head), FedPer-head (local head only),
  FedRep (local normalisation + head; head trained first each round), Ditto, logit-adjusted FedAvg
  (FedLA; client class priors, tau = 1).
* Scenarios: S1 (two hospitals), S2 (ten clients, Dirichlet 0.3), S3 (ten clients, IID within site).

## 6. Pretrained backbone

ImageNet MobileNetV3-L, fully fine-tuned: centralised, local, FedAvg, FedBN, FedPer; learning rate
{0.003, 0.01} x local epochs {1, 3}; S1-S3; seeds 100-104; same selection rule.

## 7. Secondary analyses (each uses the configuration selected for that method in S1, or in S2 for
the Dirichlet variants)

1. Prior shift (S2, S3): every client's model is also scored on its whole site's test set; client-
   balanced summaries; Dirichlet alpha 0.1 and 1.0 (local, FedAvg, FedBN, FedPer, Ditto).
2. Shared classes: normal, earwax and COM only, Site 1 subsampled to Site 2's class shares (local,
   centralised, FedAvg, FedBN, FedPer).
3. Shortcuts: hospital identity predicted by a centralised Fenet5 (all classes; shared classes);
   colour-statistics logistic regression for diagnosis and for hospital; grayscale input and a
   circular border mask (centralised, local, FedBN, FedPer).
4. Differential privacy: frozen MobileNetV3-L with a trained head, DP-FedAvg (no class counts are
   released) and DP-local, epsilon in {2, 4, 8} and non-private, delta = 1e-4, learning rate
   {0.05, 0.1, 0.2} chosen on validation (the selection itself is not covered by the guarantee).
5. Three hospitals (S4: Chile, Turkey, KPJ as clients): centralised, local, FedAvg, FedBN, FedPer, with
   the S1 grid and the same selection rule.
6. Unseen hospital: every S1 model scored on a fixed test half of KPJ (by case group): as deployed at
   each site; with batch-norm statistics re-estimated on the unlabelled adaptation half (AdaBN);
   and after 5 epochs of fine-tuning on the labelled adaptation half (lr 0.005).
7. Operating thresholds: the AOM decision threshold at Site 2 is chosen on validation predictions
   (Youden index) and applied once to the test set.

## 8. Analysis

Per-site and site-balanced macro-F1, balanced accuracy, MCC, per-class precision, sensitivity,
specificity and NPV, with raw counts. Absent classes are excluded from macro averages at a site.
Confidence intervals: two-level bootstrap as in v1 (seeds, then groups within site), and seed-level
paired differences are reported alongside. These describe the variability of training and of
images from the evaluated collections, not of patients or hospitals in general. No equivalence
margin is pre-specified, so no equivalence claim is made.

Confirmatory family (Holm-adjusted together, Fenet5, macro-F1 on the pooled test set): FedBN - FedAvg,
FedPer - FedBN and FedPer - local, each in S1, S2 and S3 (nine comparisons, which re-test the v1
findings), plus FedPer - local and FedBN - FedAvg at Site 2 on the untouched cohort (S1 models), for
eleven in all. Every other comparison is exploratory and reported without adjustment. Bootstrap:
10,000 resamples.

## Departures

* 2026-12-07, before any v2 model was trained: the duplicate groups are computed by the same code
  (`curate_v2.py`, `finalize_groups_v2.py`) inside every stage-1 run instead of once, because the
  single curation run was held in the GPU queue. All runs of one seed share one machine, so every
  paired comparison uses one set of groups; the group files from all runs are saved and compared,
  and any disagreement is reported.
* 2026-12-08, found while describing the data, after the stage-1 runs: the Turkish-956 folder of chronic
  suppurative otitis media is spelled "Chornic" in the Kaggle release, which the loader's name match
  ("csom" or "chronic") missed. Its 63 images were therefore not read: the untouched cohort contains
  normal, AOM, earwax and myringosclerosis images but no COM, and those 63 images were not checked for
  overlap. Training and the development test sets are not affected. Rerunning every two-site model to add
  them was not feasible, so the untouched-cohort results are reported for the four classes it contains.
