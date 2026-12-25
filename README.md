# Fixed-Subspace Adaptation

This repository contains the implementation of fixed-output low-rank adapters for studying gradient-informed subspace selection in visual domain generalization.

It supports DINOv3 and C-RADIOv3-B on PACS and OfficeHome, with source-only learning-rate selection and held-out target-domain evaluation.

For a fixed output basis, the update is **ΔW = (α/r) U A**: the orthonormal columns of `U` remain fixed and only `A` is learned. Source-gradient-derived subspaces align strongly with learned LoRA updates, while target transfer benefits depend on backbone and optimization calibration. The method does not claim universal superiority over Standard LoRA or Random Fixed.

**Working paper:** *When Do Gradient Subspaces Help? Step Scale, Geometry, and Transfer in Visual Adaptation*. Public paper link, venue status and final citation metadata are pending; no accepted-publication status is asserted.

## Supported methods

| CLI name | Method | 
|---|---|
| `standard_lora` | Two trainable low-rank factors | 
| `random_fixed` | Seeded Gaussian-QR output basis | 
| `mean_gradient_fixed` | Leading left singular vectors of the mean source gradient | 
| `second_moment_fixed` | Leading eigenvectors of the **uncentered** gradient second moment | 
| `pica` | Pretrained-weight right singular vectors; output coefficients shared by qkv/proj function | 

The maintained comparison uses rank 8, alpha 8, no adapter dropout, and fused qkv/output projections in the last two transformer blocks. Backbones: **DINOv3 ViT-S/16** and **C-RADIOv3-B**. Datasets: **PACS** and **OfficeHome**. Other backbones, datasets, and supplementary ablations are not included in this package.

## Installation

Use Python 3.11. Create a fresh environment and install PyTorch/torchvision using the [official platform instructions](https://pytorch.org/get-started/previous-versions/). The verified versions are PyTorch **2.7.1**, torchvision **0.22.1**; CPU tests here used the CUDA 12.8 build with CUDA disabled.

```bash
python -m venv .venv
source .venv/bin/activate
# Example: the verified CUDA 12.8 versions (choose a different official wheel index if needed).
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For C-RADIOv3-B, also install `requirements-radio.txt`. For tests, install `requirements-dev.txt`. No model or dataset is downloaded by importing this project or running its tests.

## Data preparation

Obtain [PACS](https://domaingeneralization.github.io/) or [OfficeHome](https://hemanthdv.github.io/officehome-dataset/) from their official sources under the applicable terms. Images are not distributed with this repository.

The default image-folder layout is:

```text
data/PACS/
  art_painting/<class_name>/*.jpg
  cartoon/<class_name>/*.jpg
  photo/<class_name>/*.jpg
  sketch/<class_name>/*.jpg
```

OfficeHome uses `Art`, `Clipart`, `Product`, `Real World` and 65 matching class folders. Class names must match across domains. Set `dataset.name` (`pacs` or `officehome`), `dataset.target_domain`, `dataset.path`, and `dataset.format` in the config (or override `--dataset`, `--target`, and `--data-path` in `main.py train`). `huggingface` format accepts a local `DatasetDict.save_to_disk()` directory with a `train` split and `image`, `domain`, integer `label` columns.

Splits are class-stratified within each source domain, with 20% source validation and seed `seed + domain_id`. The held-out target is excluded before source label/image loading. Each run records its ordered source membership. An optional `dataset.split_manifest` can supply exact `source_train`/`source_validation` rows containing `row_index`, `domain`, `label`.

Image-folder enumeration is deterministic, though it may differ from an Arrow-backed dataset's row order. Reproducing an exact split membership requires the same ordered dataset snapshot and class/domain mapping; dataset snapshots and split membership files are not redistributed.

## Pretrained models

### DINOv3 ViT-S/16

Use the [official DINOv3 repository and checkpoint access instructions](https://github.com/facebookresearch/dinov3). Accept its terms and obtain the ViT-S/16 LVD1689M checkpoint separately.

```bash
mkdir -p assets
git clone https://github.com/facebookresearch/dinov3.git assets/dinov3
git -C assets/dinov3 checkout --detach 6876159a11b4df116f30f667f8c9888617df0751
```

Place the checkpoint at `assets/dinov3_vits16_pretrain_lvd1689m.pth`, or edit `backbone.weights`. The config records the verified checkpoint SHA-256. Source and weight identities are checked before construction.

### C-RADIOv3-B

Use the official [NVIDIA model page](https://huggingface.co/nvidia/C-RADIOv3-B) and review its model/code terms. Download the pinned snapshot yourself after installing the RADIO dependencies:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('nvidia/C-RADIOv3-B', revision='44653a0482cf460bb4f12595fc3cc3dfecc403d1', local_dir='assets/cradio_v3_b', allow_patterns=['*.py','*.json','*.safetensors','README.md'])"
```

Select `configs/cradio.yaml`. Its local custom model code is loaded with `trust_remote_code=True`, `local_files_only=True`; pinned code, config and weight hashes are checked. No third-party code or weights are vendored. DINOv3 uses normalized 224-pixel crops; RADIO uses RGB `[0,1]` tensors at 256 pixels and its internal conditioner.

## Training and evaluation

Run commands from the repository root after preparing data and pretrained assets.

```bash
python main.py train --config configs/default.yaml \
  --method mean_gradient_fixed --output outputs/pacs_mean_seed0

python main.py evaluate --checkpoint outputs/pacs_mean_seed0/checkpoint_best.pt \
  --output outputs/pacs_mean_seed0/target.json
```

This minimal example uses the predeclared LR in the config. Training reads only sources; target evaluation is a separate command. Checkpoints contain adapted parameters, fixed bases and classifier state, not pretrained backbone weights. A fresh output directory is required.

The two gradient methods use a 3-epoch source linear probe, 50 domain-balanced minibatch cross-entropy gradients, and CPU FP64 accumulation/decomposition. The probe backbone and head are discarded before fitting the final model with a fresh classifier. Mean and Second-Moment share one source-only basis cache per split/backbone/seed.

The paper protocol uses SGD momentum 0.9, weight decay 0, classifier LR 0.01, 50-epoch cosine decay and patience 10. Checkpoints use the **first strict maximum** of source-validation domain-macro accuracy. Model/classifier/fitting RNG streams are kept separate.

`domain_balanced_full_coverage` is the default paper sampler: each training and gradient-collection minibatch draws 16 images from each of the three source domains (batch size 48) across `ceil(max_d n_d / 16)` batches per epoch, traversing each domain in a random permutation without replacement and reshuffling/cycling smaller domains upon exhaustion while avoiding within-batch duplicates whenever `n_d >= 16`. `--sampler fixed_subset` is an optional fixed-size alternative that caps each epoch to `min_d floor(n_d / 16)` batches.

## Source-only study grid

The default grid uses three seeds and LRs `0.003, 0.01, 0.03`. It prints commands unless `--execute` is supplied. One backbone/dataset with all five methods plans 180 source fits.

```bash
python scripts/run_source_grid.py --config configs/default.yaml --output outputs/grid
# Extended 5-LR grid for Mean and Random:
python scripts/run_source_grid.py --config configs/default.yaml --output outputs/grid_5lr \
  --methods mean_gradient_fixed random_fixed --lrs 0.001 0.003 0.01 0.03 0.1
# After reviewing the plan and resource requirements:
python scripts/run_source_grid.py --config configs/default.yaml --output outputs/grid --execute
python main.py select --records outputs/grid/records.json --output outputs/grid/source_selection.json
python main.py evaluate-selected --selection outputs/grid/source_selection.json --output outputs/selected
python main.py aggregate --records outputs/selected/records.json --output outputs/summary.json
```

LRs are selected separately for each backbone/dataset/target/method/sampler group from source scores only. Every tested LR requires exactly three terminal seeds. A numerical failure makes that LR ineligible; missing fits block selection. Scores are summed in seed `0 → 1 → 2` order and divided by 3. Exact ties prefer `0.01 → 0.003 → 0.03 → 0.001 → 0.1 → 0.0003 → 0.3`. Only actually supplied LR arms are eligible.

The freeze binds selected checkpoints before target evaluation. Aggregation requires all four targets and three seeds and weights targets equally, regardless of image count. Use a new grid for a different sampler or training protocol.

## Structure and tests

```text
main.py                train / select / evaluate / aggregate
configs/               explicit DINOv3 and C-RADIOv3-B defaults
src/                   methods, models, gradients, data, training, selection
scripts/               source-grid planner
tests/                synthetic CPU tests
```

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

Tests cover matrix orientation/scaling, parameter sharing, orthonormality, sampler coverage, splits, source-only LR decisions, compact checkpoints, and a tiny CPU source-fit smoke test without requiring pretrained weights or datasets. Full GPU runs require separately downloaded backbones and datasets, and floating-point results can vary across hardware and dependency versions.

## Citation and acknowledgments

Project BibTeX and public paper URL will be added when finalized. Please cite the original DINOv3, RADIO, LoRA, PiCa and dataset papers when using their components. The PiCa baseline follows [PiCa: Parameter-Efficient Fine-Tuning with Column Space Projection](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b9f2c7f6cc690434047ec546c83270dc-Abstract-Conference.html).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for external dependencies and terms.
