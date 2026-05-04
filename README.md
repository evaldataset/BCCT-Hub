# BCCT-Hub: Bitrate-Constrained Convergence & Transport

**A unified framework and toolkit for studying representation convergence, latent space design, and cross-model transport.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

---

## Overview

Three research threads study the same phenomenon — how learned representations relate across models — but in isolation:

1. **Representation Convergence** measures alignment between models (PRH, CRH, Aristotelian critique)
2. **Latent Space Design** engineers information density for generation (UL, RAE, DC-AE)
3. **Cross-Model Transport** connects independently trained representations (stitching, merging, arithmetic)

**BCCT** unifies them with a single thesis:

> *BCCT-Hub provides standardized metrics, protocols, and pre-computed atlases for measuring representational compatibility across model pairs. Model family is the strongest observed predictor of transport success, with bitrate proxy mismatch and objective compatibility also contributing.*

## Key Concepts

| Symbol | Name | What it measures |
|--------|------|-----------------|
| R | Representation Bitrate | Information surviving compression (bits/dim) |
| τ | Transport Linearity Score | Whether a linear map suffices for cross-model transport |
| λ | Alignment Locality | Local (Aristotelian) vs. global (Platonic) convergence |
| TAI | Transport Asymmetry Index | Directional imbalance in transport quality |
| — | Convergence Regime | Phase Diagram classification: Collapsed / Local-Only / Convergent / Divergent |
| Δ | Bottleneck Mismatch | Difference in information capacity between models |

## The BCCT Phase Diagram

The framework organizes model pairs into four regimes:

```
                        ┌─────────────────────────────────┐
    High Alignment      │         CONVERGENT              │
    (S_local > thresh)  │   τ ≈ 1, linear transport works │
                        │   (same-family, matched R)      │
                        ├─────────────────────────────────┤
    Med Alignment       │         LOCAL-ONLY              │
    (local > global)    │   0.5 < τ < 0.9, partial        │
                        │   (cross-arch, same objective)  │
                        ├─────────────────────────────────┤
    Low Alignment       │  COLLAPSED  │    DIVERGENT      │
    (S_local < thresh)  │  (low R)    │    (high R, but   │
                        │             │     incompatible)  │
                        └─────────────┴───────────────────┘
                          Low R ────────────── High R
                              Representation Bitrate
```

## Installation

```bash
# From source (recommended for development)
git clone https://github.com/bcct-hub/latent.git
cd latent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Core package only
pip install -e .

# Full dependencies (transformers, diffusers, wandb, etc.)
pip install -e ".[full]"
```

## Quick Start

### 1. Compute BCCT Metrics

```python
import torch
from latent.metrics import (
    null_calibrated_mutual_knn,
    centered_kernel_alignment,
    alignment_locality,
    transport_linearity_score,
    transport_asymmetry_index,
    representation_bitrate,
    bottleneck_mismatch,
    classify_regime,
)

# Two sets of representations (N samples, D dimensions)
z_a = torch.randn(1000, 768)  # e.g., from DINOv2-ViT-B
z_b = torch.randn(1000, 1024) # e.g., from CLIP-ViT-L

# Alignment metrics
s_local, _, _ = null_calibrated_mutual_knn(z_a, z_b, k=10, n_permutations=100)
s_global = centered_kernel_alignment(z_a, z_b)
lambda_val, _, _ = alignment_locality(z_a, z_b, k=10, n_permutations=100)

# Transport metrics
tau_result = transport_linearity_score(z_a, z_b)
tau = tau_result.tau
tai_result = transport_asymmetry_index(z_a, z_b)

# Bitrate metrics
r_a = representation_bitrate(z_a).bitrate
r_b = representation_bitrate(z_b).bitrate
delta = bottleneck_mismatch(z_a, z_b)

# Regime classification (takes scalar metrics, not tensors)
regime = classify_regime(bitrate=(r_a + r_b) / 2, s_local=s_local, tau=tau)
print(f"Regime: {regime.regime}")
```

### 2. Generate a BCCT Scorecard

```bash
# CLI usage
bcct-scorecard --model-features data/features/dinov2_vitb14.pt \
               --ref-features data/features/clip_vitl14.pt \
               --format latex
```

### 3. Run Evaluation Protocols

```python
from latent.evaluation.protocols import (
    run_bitrate_sweep,
    run_neighborhood_alignment,
    run_transport_stress_test,
)

# Protocol 1: Bitrate Sweep
sweep_results = run_bitrate_sweep(features_a, features_b)

# Protocol 2: Neighborhood-First Alignment
alignment_results = run_neighborhood_alignment(features_a, features_b, k=10)

# Protocol 3: Transport Stress Test
stress_results = run_transport_stress_test(features_a, features_b)
```

### 4. Extract Features & Compute Alignment Atlas

```bash
# Extract features from 20 pretrained models
python scripts/extract_features.py --output-dir data/features --device cuda:0

# Compute all pairwise BCCT metrics
python scripts/compute_alignment_atlas.py \
    --features-dir data/features \
    --output data/atlas.json
```

## Project Structure

```
latent/
├── src/latent/
│   ├── metrics/              # BCCT metric implementations
│   │   ├── alignment.py      #   mutual k-NN, CKA, alignment locality
│   │   ├── transport.py      #   transport linearity, asymmetry index
│   │   ├── bitrate.py        #   effective rank, bitrate, mismatch
│   │   └── regime.py         #   4-regime classifier
│   ├── evaluation/
│   │   ├── protocols.py      #   3 standardized protocols
│   │   └── scorecard.py      #   Scorecard generator (LaTeX/MD/JSON)
│   └── utils/
│       └── config.py         #   Configuration system
├── paper/
│   ├── main.tex              # Full paper (LaTeX)
│   ├── sections/             # 9 sections (Markdown source)
│   ├── figures/              # 7 publication-quality figures
│   └── references.bib        # 120+ citations
├── scripts/
│   ├── extract_features.py   # 20-model feature extraction
│   ├── compute_alignment_atlas.py  # Pairwise metric computation
│   └── figures/              # Figure generation scripts
├── tests/                    # 47 unit tests
├── configs/                  # Experiment configurations
└── docs/                     # Research notes & landscape
```

## BCCT Vocabulary (LaTeX Macros)

For consistent notation in papers:

```latex
\newcommand{\repbitrate}{\ensuremath{\mathcal{R}}}
\newcommand{\translin}{\ensuremath{\tau}}
\newcommand{\alignloc}{\ensuremath{\lambda}}
\newcommand{\tai}{\ensuremath{\mathrm{TAI}}}
\newcommand{\botmis}{\ensuremath{\Delta}}
```

## Three Evaluation Protocols

| Protocol | Purpose | Cost |
|----------|---------|------|
| **Bitrate Sweep** | Isolate bitrate's effect on alignment/transport | 1 GPU, ~1 hour |
| **Neighborhood-First Alignment** | Disambiguate local vs. global alignment | 1 GPU, ~30 min |
| **Transport Stress Test** | Evaluate bidirectional transport quality | 1 GPU, ~2 hours |

## Model Registry

The feature extraction pipeline supports 20 pretrained models across 8 families:

| Family | Models | Objective |
|--------|--------|-----------|
| DINOv2 | ViT-S/B/L/G | Self-supervised |
| CLIP | ViT-B/32, ViT-B/16, ViT-L/14 | Contrastive |
| ResNet | 50, 101 | Supervised |
| ViT | B/16, L/16 | Supervised |
| ConvNeXt | Base, Large | Supervised |
| MAE | ViT-B, ViT-L | Self-supervised |
| BEiT | Base, Large | Self-supervised |
| MLP-Mixer | B/16 | Supervised |

## Five Falsifiable Predictions (BCCT Hypotheses v1)

| # | Prediction | Testable with |
|---|-----------|---------------|
| P1 | Bitrate mismatch >2× → linear stitching fails (τ < 0.5) | Transport Stress Test |
| P2 | Alignment ∝ log(params) at fixed objective | Bitrate Sweep across scales |
| P3 | Generative < discriminative alignment at matched bitrate | Wilcoxon rank-sum test |
| P4 | TAI predicted by objective > architecture | Two-way ANOVA |
| P5 | 3-modal aligned latent ≥70% pairwise by 2028 | Annual tracking |

## Development

```bash
# Enforced quality gates (the released package passes these on a clean checkout):
ruff check src/ tests/ scripts/
pytest tests/ -v --tb=short          # 65 unit/integration tests

# Optional checks (configured but not enforced as a release gate; see notes below):
ruff format --check .
pyright src/
```

**Note on optional checks.** `ruff format --check` flags formatting drift in scripts whose
authors prefer hand-aligned tables and matplotlib config dicts; we keep those scripts
out of the auto-format gate so reviewers can read them in their original form. `pyright`
under default settings reports many `unknownMemberType` warnings driven by missing
upstream `torch` type stubs; running `pyright` against a checkout that has the
`torch[*]` stub package installed is left as an optional development step rather than
a release gate. The numbers reported in the paper are produced by code that passes
`ruff check` and `pytest` on the clean checkout.

## Citation

If you use BCCT-Hub in your research, please cite:

```bibtex
@article{bcct2026,
  title={Bitrate-Constrained Convergence \& Transport: A Unified Framework
         for Representation Convergence, Latent Space Design,
         and Cross-Model Transport},
  author={Anonymous},
  journal={Transactions on Machine Learning Research},
  year={2026},
  note={Under review}
}
```

## Key References

- **PRH**: Huh et al., "The Platonic Representation Hypothesis," ICML 2024
- **UL**: Heek et al., "Unified Latents," Google DeepMind, 2026
- **Aristotelian View**: Gröger et al., "Revisiting the PRH: An Aristotelian View," 2026
- **Model Stitching**: Bansal et al., "Revisiting Model Stitching," NeurIPS 2021
- **Relative Representations**: Moschella et al., ICLR 2023
- **GeoIB**: "Geometric Information Bottleneck," ICLR 2026

## License

Apache 2.0. See [LICENSE](LICENSE) for details.

The dataset side of the release (atlas JSONs, pre-extracted feature tensors,
experiment JSONs, and the 88-paper meta-analysis CSV) is described by a
Croissant 1.0 metadata file at [`data/croissant.json`](data/croissant.json),
which carries SHA-256 hashes for every atlas file and the five Responsible-AI
metadata fields (data limitations, biases, personal/sensitive information,
use cases, and social impact) required by the NeurIPS 2026 Evaluations &
Datasets Track. The file passes `mlcroissant validate --jsonld
data/croissant.json` cleanly.

Source benchmarks (CIFAR-100, STL-10, WikiText-103, LibriSpeech test-clean)
remain under their original upstream licenses; we redistribute only
deterministic numerical activations and per-pair metric outputs derived from
them, never the source images, audio, or text.
