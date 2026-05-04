# BCCT-Hub Artifact Manifest

This manifest maps every paper claim, table, figure, and JSON result to its
producing script and input data. All scripts use `seed=42` unless noted.

## 0. Release metadata and license

| Artifact | Path | Notes |
|---|---|---|
| Apache-2.0 license | `LICENSE` | Applies to all derivative numerical artifacts (atlas JSONs, feature `.pt` tensors, experiment JSONs, `meta_analysis.csv`, code) |
| Croissant 1.0 metadata | `data/croissant.json` | Validated with `mlcroissant validate --jsonld data/croissant.json`; includes core fields and the five required RAI fields (limitations, biases, sensitive info, use cases, social impact) |
| Per-stage runtime budget | Appendix C, Table~\ref{tab:runtime} | Wall-clock per script on a single A100 |

Source-data licensing for upstream benchmarks (CIFAR-100 MIT-style, STL-10 permissive, WikiText-103 CC BY-SA 3.0, LibriSpeech CC BY 4.0) is documented in `data/croissant.json` `rai:dataCollection` and in the paper's Appendix Reviewer Checklist.

## 1. Core atlases (input to all analyses)

| Artifact | Script | Input | Description |
|---|---|---|---|
| `data/atlas.json` | `scripts/compute_alignment_atlas.py` | `data/features/*.pt` | 190-pair vision atlas (20 encoders) |
| `data/llm_atlas.json` | `scripts/llm_experiment.py` | WikiText-103 | 36-pair LLM atlas (9 models) |
| `data/audio_atlas.json` | `scripts/compute_audio_atlas.py` | LibriSpeech test-clean | 15-pair audio atlas |
| `data/video_atlas.json` | `scripts/compute_video_atlas.py` | STL-10 pseudo-clips | 15-pair video atlas |

## 2. Main-paper tables

| Table | Label | Source artifact | Script/regenerator |
|---|---|---|---|
| Table 1 | `tab:vocabulary` | Handwritten (definitions) | — |
| Table 2 | `tab:repro_spec` | Handwritten (reproducibility spec) | — |
| Table 3 | `tab:cka_tau_main` | `data/experiments/tau_vs_cka_divergence.json` | derived inline from `data/atlas.json` (see Appendix~E for full 35-case table) |
| Table 4 | `tab:holdout` | `data/experiments/holdout_validation.json` | `scripts/holdout_predictive_validation.py` |

## 3. Main-paper figures

| Figure | Label | Source | Regenerator |
|---|---|---|---|
| Fig 1 | `fig:framework_overview` | `paper/figures/tikz_framework.pdf` | TikZ source in supplementary |
| Fig 2 | `fig:phase_diagram` | `paper/figures/fig01_phase_diagram.pdf` | `scripts/figures/fig01_phase_diagram.py` (reads `data/atlas.json`) |
| Fig 3 | `fig:bitrate_experiment` | `paper/figures/fig08_bitrate_sweep.pdf` | `scripts/figures/fig08_bitrate_sweep.py` |

## 4. Appendix tables

| Table | Label | Source artifact |
|---|---|---|
| Table 5 | `tab:pred_vs_diag` | Derived from `data/experiments/holdout_validation.json` |
| Table 6 | `tab:evidence_domain` | Derived from all four atlases |
| Table 7 | `tab:cka_tau_divergence` | `data/experiments/tau_vs_cka_divergence.json` |
| Table 8 | `tab:survey_comparison` | Handwritten (comparison with surveys) |
| Table 9 | `tab:artifacts` | This manifest |
| Table 10 | `tab:reviewer_checklist` | Handwritten (claim/evidence/limit audit) |

## 5. Statistical analyses (reproducible)

| Claim in paper | Artifact | Script |
|---|---|---|
| Mixed-effects family $\beta=0.20$ | `data/experiments/mixed_effects_analysis.json` | `scripts/mixed_effects_analysis.py` |
| Block bootstrap $\rho=-0.70$ CI $[-0.82,-0.43]$ | same | same |
| LOFO cross-validation | `data/experiments/holdout_validation.json` | `scripts/holdout_predictive_validation.py` |
| P1 threshold AUROC=0.60 | `data/experiments/p1_threshold.json` | `scripts/p1_threshold_verification.py` |
| Regime clustering ARI=0.11 | `data/experiments/regime_clustering.json` | `scripts/regime_clustering.py` |

## 6. Downstream / utility experiments

| Claim | Artifact | Script |
|---|---|---|
| Stitching $\rho=0.42$ (retrained) | `data/experiments/stitching_validation.json` | `scripts/stitching_validation.py` |
| Retrieval $\slocal$ $\rho=0.76$ | `data/experiments/retrieval_downstream.json` | `scripts/retrieval_downstream.py` |
| Model selection target-dependent | `data/experiments/model_selection_utility.json` | `scripts/model_selection_utility.py` |
| Probe variance median std=0.004 | `data/experiments/probe_variance.json` | `scripts/probe_variance.py` |

## 7. Robustness experiments (appendix C)

| Claim | Artifact | Script |
|---|---|---|
| k-NN sensitivity 14/15 stable | `data/experiments/knn_sensitivity.json` | `scripts/knn_sensitivity.py` |
| Transport metric ablation | `data/experiments/metric_ablation.json` | `scripts/metric_ablation.py` |
| STL-10 vs CIFAR-100 85.7% agreement | `data/stl10_vs_cifar100_comparison.json` | `scripts/stl10_robustness.py` |

## 8. Feature extraction

| Output | Script | Notes |
|---|---|---|
| `data/features/*.pt` | `scripts/extract_features.py --dataset cifar100` | CIFAR-100 test (5000 images) |
| `data/features_train/*.pt` | `scripts/extract_features_train.py` | CIFAR-100 train subset (5000 images, seed=42) |
| `data/cifar100_test_labels.pt` | `scripts/extract_features.py` | Test labels |
| `data/cifar100_train_labels.pt` | `scripts/extract_features_train.py` | Train subset labels |

## 9. Environment

- Python 3.11+
- PyTorch 2.2+, CUDA 12.1 (tested on NVIDIA A100)
- Full dependencies: `pip install -e ".[full]"` (see `pyproject.toml`)
- Determinism: all stochastic ops use `seed=42`
- Expected runtime for full atlas: ~3.5 GPU-hours on A100

## 10. Quick-start reviewer smoke test

```bash
pip install -e .
bcct-scorecard --fast \
  --model-features data/features/dinov2_vitb14.pt \
  --ref-features   data/features/clip_vitl14.pt \
  --format json
# Completes in ~15 seconds on A100
```

## 11. Release checklist

- [x] `pytest tests/` — 65/65 passing
- [x] `ruff check src/ tests/ scripts/` — clean
- [x] `bcct-scorecard --fast` — works on real features
- [x] Headline JSON artifacts (mixed-effects, holdout, retrieval, atlas) match abstract/§5 claims; figure-level captions are kept conservative — see CHECK.md addendum for any pair-specific wording adjustments
- [x] Random seeds fixed (`seed=42`)
- [x] Feature files include `model_config` metadata
