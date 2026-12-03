# SWMF-TCN

**SWMF-TCN** (*Staged Water–Meteorology Fusion Temporal Convolutional Network*) is a compact causal temporal convolutional architecture for 15-minute, 24-hour-ahead dissolved oxygen (DO) forecasting. Separate water-quality and meteorological stems encode standardized observations together with binary observation masks, while fixed block-diagonal connectivity masks regulate cross-source interaction across six causal double-convolution residual blocks (`41,080` nominal trainable parameters; `28,792` structurally active under the intermediate schedule).

This repository accompanies the *Environmental Monitoring and Assessment* manuscript *"A Staged Water–Meteorology Fusion Temporal Convolutional Network for High-Frequency Dissolved Oxygen Forecasting"* and provides the complete preprocessing, training, benchmarking, ablation, and evaluation pipeline.

## Repository Structure

```text
swmf-tcn/
├── src/nerrs_faith/
│   ├── benchmark/models/   # SWMF-TCN and baseline architectures
│   ├── neon_io.py          # NEON raw CSV loading
│   ├── neon_pipeline.py    # 15-minute QA aggregation and scaling
│   └── hslf_training.py    # Core training and prediction loop
├── supporting/             # Training extensions, metrics, and paired bootstrap
├── analysis/               # Horizon-band and bootstrap helpers
├── configs/
│   ├── neon_onsite_group_v1.yaml  # Site, split, and data-path configuration
│   ├── final_runs.json            # 36-run training and ablation matrix
│   └── data_contract.json         # Prepared dataset contract
├── scripts/
│   ├── release.py          # Unified CLI (prepare, plan, train, predict, evaluate, bootstrap)
│   └── check_release.py    # Self-contained CPU verification suite (synthetic data)
├── third_party/PatchTST/   # Vendored PatchTST core and upstream licenses
├── data/                   # Local directory for downloaded NEON products
├── LICENSE                 # MIT License
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.11
- PyTorch 2.7+ (CUDA-capable GPU recommended for training)
- NumPy, pandas, PyArrow, and PyYAML

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Preparation

The study uses high-frequency aquatic water-quality and meteorological observations from three National Ecological Observatory Network (NEON) stream sites: Río Cupeyes (`CUPE`, Domain D04), Sycamore Creek (`SYCA`, Domain D14), and West St. Louis Creek (`WLOU`, Domain D13), with two active aquatic monitoring positions (`101` and `102`) per site. Raw observations and trained checkpoints are not distributed in this repository.

Place the downloaded NEON monthly directories and sensor-position CSVs under `data/raw/<SITE>/<water|humidity|precipitation>/` (or update the `raw.*_roots` paths in `configs/neon_onsite_group_v1.yaml`), then run:

```bash
python scripts/release.py prepare
```

## Quick Start

All CLI commands should be run from the repository root (`swmf-tcn/`).

### 1. Inspect the 36-Run Experiment Matrix

```bash
python scripts/release.py plan --experiment all
```

### 2. Train Models and Ablation Variants

```bash
python scripts/release.py train --experiment all --device cuda
```

Use `--experiment benchmark`, `--experiment fusion`, or `--experiment weather` (with optional `--model` and `--seed {2026,2027,2028}`) to run a specific subset.

### 3. Generate Predictions

```bash
python scripts/release.py predict --experiment benchmark --split test --device cuda
```

### 4. Evaluate Metrics and Paired Block Bootstrap

```bash
python scripts/release.py evaluate \
  --prediction-root outputs/release_predictions/test \
  --output outputs/release_metrics/test

python scripts/release.py bootstrap \
  --candidate outputs/release_predictions/test/f4_depth_f4_mid/seed-2026.parquet \
  --comparator outputs/release_predictions/test/tcn_mv/seed-2026.parquet \
  --seed 2026 \
  --output outputs/release_metrics/bootstrap_seed2026.json
```

### 5. Offline CPU Verification

Run the synthetic-data unit and integration checks (requires no NEON downloads or GPU):

```bash
python scripts/check_release.py
```

## Paper-to-Code Model Mapping

| Paper model name | Repository identifier | Experiment role |
| --- | --- | --- |
| SWMF-TCN (Intermediate, Full) | `f4_depth_f4_mid` | Primary proposed model (2024 test & 2023 ablations) |
| SWMF-TCN (Early) | `f4_depth_f0_early` | 2023 SWMF-TCN fusion-depth ablation (0 separated blocks) |
| SWMF-TCN (Late) | `f4_depth_f6_late` | 2023 SWMF-TCN fusion-depth ablation (6 separated blocks) |
| SWMF-TCN (Weather-zeroed) | `f4_depth_f4_mid_weather_zeroed` | 2023 fixed-architecture meteorological-input ablation |
| Ordinary TCN (Early) | `fusion_f0_early` | 2023 ordinary-TCN fusion-stage ablation (0 separated layers) |
| Ordinary TCN (Intermediate) | `fusion_f4_mid` | 2023 ordinary-TCN fusion-stage ablation (4 separated layers) |
| Ordinary TCN (Late) | `fusion_f7_late` | 2023 ordinary-TCN fusion-stage ablation (7 separated layers) |
| TCN-MV | `tcn_mv` | 2024 unrestricted causal TCN benchmark |
| DLinear-MV | `dlinear_mv` | 2024 decomposition-based linear benchmark |
| PatchTST-MV | `patchtst_mv` | 2024 multivariate patch Transformer benchmark |
| Shared-GRU | `shared_gru` | 2024 recurrent GRU benchmark |
| LSTM-MV | `lstm_mv` | 2024 recurrent LSTM benchmark |
| Persistence | `persistence` | 2024 deterministic origin-DO persistence reference |
| 24-h seasonal persistence + fallback | `seasonal_24h_with_persistence_fallback` | 2024 deterministic diurnal-persistence reference |

## License and Third-Party Software

- **SWMF-TCN code:** Released under the [MIT License](LICENSE).
- **Vendored third-party code (`third_party/PatchTST/`):** Retains four unmodified files from [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) under the Apache-2.0 License ([`third_party/PatchTST/LICENSE`](third_party/PatchTST/LICENSE)), including `layers/RevIN.py` derived from [ts-kim/RevIN](https://github.com/ts-kim/RevIN) under the MIT License ([`third_party/PatchTST/REVIN_LICENSE`](third_party/PatchTST/REVIN_LICENSE)).
