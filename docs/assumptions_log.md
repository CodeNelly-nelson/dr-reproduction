# Assumptions Log

Every entry here documents a decision made where the paper did not specify
an implementation detail. Each entry states: what was missing, what we
assumed, why, and where it's implemented.

---

## 1. Random seed

- **Missing:** The paper never states a random seed.
- **Assumed:** Fixed seed `42`, applied globally to Python, NumPy, and TensorFlow.
- **Why:** Any fixed value is equally arbitrary; 42 is chosen purely as a
  conventional default. What matters for reproducibility is that it is
  fixed and documented, not its specific value.
- **Implemented in:** `configs/base_config.yaml` (`seed: 42`),
  `src/dr_reproduction/utils/seed.py::set_global_seed`.

## 2. TensorFlow version

- **Missing:** The paper states only "TensorFlow 2.x".
- **Assumed:** Pinned to `2.15.0`.
- **Why:** A widely-used, stable TF2 release compatible with Google Colab
  at the time of writing; pinning avoids silent behavior drift across TF
  minor versions during the reproduction.
- **Implemented in:** `configs/base_config.yaml`, `pyproject.toml`,
  `requirements.txt`.

## 3. IDRiD segmentation dataset split strategy

- **Missing:** The paper states an 80/10/10 train/val/test split for the
  IDRiD segmentation dataset, but IDRiD ships an official 54-image
  "Training Set" / 27-image "Testing Set" boundary that is not directly
  reconcilable with an 80/10/10 ratio over all 81 images.
- **Assumed:** Preserve the official 27-image test set as our test split
  untouched. Subdivide only the official 54-image training set into
  train/val (85/15 of the 54, i.e. ~46 train / ~8 val).
- **Why:** Preserves comparability with other published IDRiD baselines
  (nearly all of which report on the official 27-image test set), and
  avoids inventing a new, non-standard test set that would make Table 5's
  SOTA comparison meaningless.
- **Implemented in:** `configs/dataset_config.yaml`
  (`datasets.idrid_segmentation.split`),
  `src/dr_reproduction/data/manifest.py::build_idrid_segmentation_manifest`.

## 4. IDRiD Disease Grading dataset split strategy

- **Missing:** The paper does not explicitly state the train/val/test split
  for the IDRiD Disease Grading external-validation dataset.
- **Assumed:** Preserve the official 413/103 train/test split (matches the
  paper's total of 516 exactly). Subdivide the 413 official training images
  into train/val (85/15), stratified by DR grade.
- **Why:** The official split is already consistent with the paper's
  reported total, so there's no ambiguity to resolve for the test set;
  stratifying the internal train/val carve-out preserves class balance
  for validation.
- **Implemented in:** `configs/dataset_config.yaml`
  (`datasets.idrid_disease_grading.split`),
  `src/dr_reproduction/data/manifest.py::build_idrid_disease_grading_manifest`.

## 5. APTOS 2019 dataset split strategy

- **Missing:** The paper does not state an explicit train/val/test split
  ratio for APTOS, only that classes were "resampled to ensure a balanced
  number of examples."
- **Assumed:** Stratified 70/15/15 train/val/test split, computed from
  `train_images/` + `train.csv` only.
- **Why:** APTOS's `test_images/` folder is the *unlabeled* Kaggle
  competition leaderboard set (no ground-truth DR grade available), so it
  cannot be used for evaluation in this reproduction at all -- it is
  ignored entirely, and all splits are carved from the labeled
  `train_images/` set instead. 70/15/15 is a standard default absent any
  other constraint from the paper.
- **Implemented in:** `configs/dataset_config.yaml`
  (`datasets.aptos2019.split`),
  `src/dr_reproduction/data/manifest.py::build_aptos_manifest`.

## 6. Optic disc removal method

- **Missing:** The paper states optic disc removal is performed on both
  IDRiD and APTOS images, but never describes the method.
- **Assumed:** Train a lightweight, plain (non-Improved) U-Net on IDRiD's
  ground-truth Optic Disc masks (available for all 81 segmentation
  images), then apply it via inference to mask out (black-fill) the optic
  disc region on APTOS and IDRiD Disease Grading images, which have no OD
  ground truth of their own.
- **Why:** We have real OD ground-truth masks for IDRiD, making a
  learned-model approach strictly more defensible and accurate than a
  classical CV heuristic (e.g. Hough-circle detection), which is also
  known to be unreliable on APTOS's variable-quality, multi-clinic images.
  The model is deliberately a lighter, plain 4-level U-Net (no residual
  blocks, no multi-scale fusion, no HSA tuning) -- NOT the paper's
  Improved U-Net -- since the paper never describes optic disc removal as
  a modeled step at all; this is our own auxiliary preprocessing tool, and
  keeping it architecturally distinct from the four paper-specified lesion
  models (MA/HE/EX/SE) avoids overstating the paper's actual scope.
- **Implemented in:** (planned) `src/dr_reproduction/models/optic_disc_unet.py`,
  as a Milestone 2.5 auxiliary step, separate from the core
  Improved U-Net → Lesion Weight Maps → ViT+CBAM → GCN → KNN pipeline.
