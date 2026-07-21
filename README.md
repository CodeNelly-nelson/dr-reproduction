# DR Reproduction

Faithful reproduction of: **Improved U-Net → Lesion Weight Maps → ViT + CBAM → GCN → KNN**
(İncir & Bozkurt, 2026, *International Journal of Imaging Systems and Technology*).

Framework: TensorFlow / Keras. Development: Colab + Google Drive, orchestrated from VS Code locally.

---

## Milestone 1: Environment Setup + Dataset Acquisition & Manifest Generation

This milestone builds the configuration system and the dataset manifest
pipeline. It does **not** yet touch model code, patching, or augmentation
(those are later milestones).

### What's included

```
dr-reproduction/
├── configs/
│   ├── base_config.yaml        # seed, paths, archive locations, TF version
│   └── dataset_config.yaml     # per-dataset split strategy
├── src/dr_reproduction/
│   ├── config/                 # schemas.py, loader.py
│   ├── utils/                  # seed.py, logging_utils.py
│   └── data/                   # manifest.py, download.py
├── tests/                      # pytest unit tests (mirrors src/ structure)
├── docs/assumptions_log.md     # every "not specified in paper" decision
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

### Local setup (VS Code)

```bash
cd dr-reproduction
python3 -m venv .venv
source .venv/bin/activate          # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
pytest -v
```

All tests run against **synthetic** dataset trees (see `tests/conftest.py`)
that mirror the real IDRiD/APTOS folder structures exactly (including the
spaces and periods in folder names, e.g. `"1. Original Images"/"a. Training Set"`).
No real dataset download is needed to run the test suite.

### Running against your real datasets (Colab)

```python
from google.colab import drive
drive.mount('/content/drive')

# Install the package (assumes you've pushed this repo to GitHub and
# cloned it into Drive, or uploaded it directly)
!pip install -e /content/drive/MyDrive/DR-Reproduction/dr-reproduction --break-system-packages -q

from dr_reproduction.config.loader import load_base_config, load_dataset_config
from dr_reproduction.data.download import extract_all_archives
from dr_reproduction.data.manifest import build_all_manifests
from dr_reproduction.utils.seed import set_global_seed

base_config = load_base_config("configs/base_config.yaml")
dataset_configs = load_dataset_config("configs/dataset_config.yaml")

set_global_seed(base_config.seed)

# Extract the three zip archives already uploaded to Drive
from pathlib import Path
extract_all_archives(
    archives=base_config.archives,
    raw_root=Path(base_config.paths.raw_root),
    raw_subdirs={name: cfg.raw_subdir for name, cfg in dataset_configs.items()},
)

# Build, verify, and persist manifests for all three datasets
manifests = build_all_manifests(base_config, dataset_configs)
manifests["aptos2019"].head()
```

### Paper correspondence

| Component | Paper section | What it resolves |
|---|---|---|
| `base_config.yaml` seed | Not specified | Fixes reproducibility gap (see `docs/assumptions_log.md` §1) |
| `dataset_config.yaml` splits | Section 3.1 | Encodes the resolved split-strategy assumptions (§3-5) |
| `manifest.py` (IDRiD segmentation) | Section 3.1, Table 1 context | Preserves official 27-image test set for SOTA comparability |
| `manifest.py` (IDRiD Disease Grading) | Section 3.1, Table 4 | Preserves official 413/103 split matching paper's total of 516 |
| `manifest.py` (APTOS) | Section 3.1, Table 2/3 | Correctly excludes the unlabeled Kaggle `test_images/` set |

See `docs/assumptions_log.md` for the full rationale behind each decision.

### Next milestone

**Milestone 2.5: Optic Disc Segmentation Model** -- a lightweight, plain
U-Net trained on IDRiD's OD ground-truth masks, used to remove the optic
disc from APTOS and IDRiD Disease Grading images before lesion
segmentation/classification (see `docs/assumptions_log.md` §6).
