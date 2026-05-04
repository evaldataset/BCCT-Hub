# Sections 4-9: Detailed Outlines

[These outlines guide the full drafts to be written next.]

---

## §4. Convergence: What Converges and What Doesn't (~5 pages)

### 4.1 Evidence FOR Convergence
- PRH: 78 vision models, mutual k-NN alignment \cite{prh2024}
- CRH: 6 alignment relations, neural collapse unification \cite{crh2025}
- MetaOthello: shared board representation across game variants \cite{chawla2026metaothello}
- Multi-task convergence: Park (2026) 5,075 cities, 7 geometric tasks \cite{park2026convergent}
- Cross-modal: LLM-vision alignment grows with scale \cite{prh2024}

### 4.2 Evidence AGAINST Convergence
- Aristotelian critique: scale confounds CKA/SVCCA; only local k-NN survives null calibration \cite{groger2026aristotelian}
- Systematic divergences in text-to-image: PixArt ≠ SD 3.5 for same concepts \cite{dunlap2025divergent}
- Divergent tasks actively harm integration during fine-tuning \cite{park2026convergent}
- "Better AI ≠ more brain-like": brain-DNN alignment plateauing \cite{linsley2025better}
- Logit distance: KL distillation preserves predictions but destroys linear-probe recoverability \cite{nielsen2026logit}

### 4.3 BCCT Resolution: Convergence is Regime-Dependent
- Phase Diagram (Figure 1): place each piece of evidence in the appropriate regime
- Collapsed → Local-Only → Convergent → Divergent as function of ($\mathcal{R}$, $S_\text{local}$, $\tau$)
- Low $\mathcal{R}$: insufficient info → no convergence (Collapsed)
- Medium $\mathcal{R}$: local structure converges, global diverges (Local-Only / Aristotelian)
- High $\mathcal{R}$ + matched objectives: full convergence (Convergent / Platonic)
- High $\mathcal{R}$ + mismatched objectives: divergence despite rich info (Divergent)
- KEY CLAIM: bitrate is necessary but not sufficient; objective match is the second axis

### 4.4 Neuroscience Bridge (~1.5 pages)
- RSA metric fragility: same data, different metric → different conclusion (Soni/Kording 2024)
- Manifold capacity quantifies information density in neural populations (Wakhloo et al. 2026)
- Efficient coding ↔ information bottleneck: shared principle across brains and DNNs
- Predictive coding ↔ SSL: biological implementation of invariance learning
- First-epoch crystallization: alignment is data-driven, not task-driven (Kapoor et al. 2025)
- "Better AI ≠ more brain-like": alignment-performance decoupling (Linsley & Serre 2025)
- BrainScore as exemplar cross-disciplinary benchmark
- BCCT framing: both brains and DNNs converge on efficient representations under capacity constraints; the question is WHICH dimensions align, not WHETHER they align

---

## §5. Latent Space Design: The Bottleneck View (~5 pages)

### 5.1 The Design Landscape
- Evolution: Pixel VAE → DC-AE → RAE → UL → (future?)
- Key trade-offs: continuous vs discrete, spatial vs channel compression
- Sander Dieleman's blog as comprehensive overview reference \cite{dieleman2025latents}

### 5.2 Bitrate as the Unifying Axis
- UL's explicit bitrate control: $\lambda(0)$, $c_\text{lf}$, sigmoid bias \cite{ul2026}
- EQ-VAE: equivariance regularization as implicit bitrate shaping \cite{eqvae2025}
- DC-AE: 32× spatial compression → extreme low-bitrate regime \cite{dcae2025}
- MMD vs KL priors: programmable priors shape bitrate distribution \cite{fruytier2026sculpting}

### 5.3 What Bitrate Controls: Theoretical Grounding
- Rate-distortion theory: representation rate = bitrate (Pereg 2026 \cite{pereg2026representation})
  - Source entropy as fundamental limit on representational reliability
- GeoIB: Fisher-Rao (distribution compression) + Jacobian-Frobenius (geometric compression) \cite{geoib2026}
  - No MI estimation needed — avoids estimator bias
  - FR term = distribution compression cost, JF term = latent expansion cost
- MDL + singular learning theory: LLC as bitrate proxy \cite{mdl_slt2025}
  - Compressibility ∝ local learning coefficient — measurable during training
- Kolmogorov-based complexity dynamics: grokking = compression phase \cite{grokking_complexity2025}

### 5.4 Reconstruction vs Generation Trade-off
- Token dim increase: improves generation but hurts reconstruction \cite{yao2025recon_vs_gen}
- BCCT resolution: optimize for TRANSPORT, not just R-D
  - A good latent is one that other models can stitch to, not just one that reconstructs well
  - This reframes the design objective: $\tau$ as a latent quality metric

---

## §6. Cross-Model Transport: Stitching, Merging, Arithmetic (~5 pages)

### 6.1 Map Taxonomy (Reference §3.3)
- Linear: Procrustes \cite{theseus2026}, whitened CCA, ridge regression
- Training-free: Relative Representations \cite{moschella2023relative}, Theseus \cite{theseus2026}
- Nonlinear: MLP adapter, FuLA \cite{fula2025}
- Generative: diffusion bridge, score-based interpolation

### 6.2 When Linear Suffices
- Empirical $\tau$ analysis across model pairs
- Conditions for $\tau > 0.9$:
  1. $\Delta < \Delta_\text{crit}$ (matched bitrate)
  2. Same training objective (or closely related)
  3. Sufficient capacity in both models
- Anna Karenina effect: good models converge → linear transport works \cite{bansal2021stitching}
- Exception: cross-modal gap ($\tau \ll 0.5$ for vision↔language)

### 6.3 Asymmetry
- Formal result: stitching is inherently asymmetric \cite{almudévar2026bridging}
- TAI measurement across representative pairs
- Asymmetry decomposition (Taxonomy 4):
  - Capacity: larger model absorbs smaller ($\text{small} \to \text{large}$ works better)
  - Objective: contrastive → generative harder than reverse
  - Data: more diverse training data → easier to absorb less diverse
- Practical implication: always report directional performance

### 6.4 Applications
- Model merging in latent space: LS-Merge \cite{lsmerge2026}
- Task vector transport: Theseus \cite{theseus2026} — Procrustes across architectures
- Latent arithmetic: Aligned SAE bimodal atoms \cite{aligned_sae2026}, Class Vectors \cite{kim2025class}
- Embedding migration (industry): dual-indexing, shadow testing → BCCT metrics validate
- Multi-model pipelines: encoder A + decoder B with transport adapter

---

## §7. Evaluation Protocols and Meta-Analysis (~4 pages)

### 7.1 Protocol 1: Bitrate Sweep
- **Setup**: Fix model family/architecture, sweep bottleneck across 5-7 levels
  - Bottleneck types: quantization (8/4/2 bit), rank reduction, noise injection, token pruning
- **Measure at each level**: $\mathcal{R}$, $S_\text{local}$, $\tau$, downstream accuracy
- **Output**: R-alignment curve, R-transport curve, R-downstream curve
- **Expected shape**: monotonic increase in alignment with $\mathcal{R}$, with possible plateau/saturation

### 7.2 Protocol 2: Neighborhood-First Alignment
- **Setup**: For any model pair, compute alignment
- **Step 1**: Null calibration — 1000 permutations, compute z-score of mutual k-NN
- **Step 2**: Report $S_\text{local}$ (null-calibrated) and $S_\text{global}$ (CKA)
- **Step 3**: Compute $\lambda = S_\text{local} / S_\text{global}$
- **Interpretation**: $\lambda > 1$ → Aristotelian; $\lambda \approx 1$ → Platonic
- **BCCT Scorecard entry**: always report both, not just one

### 7.3 Protocol 3: Transport Stress Test
- **Setup**: For each model pair, fit linear and MLP maps in both directions
- **Measure**: $\tau(A,B)$, $\tau(B,A)$, TAI
- **Vary**: $\Delta$ by using different bottleneck levels from Protocol 1
- **Output**: Phase Diagram data points (one per model pair × bottleneck level)
- **Expected**: higher $\Delta$ → lower $\tau$, higher TAI

### 7.4 BCCT Scorecard
- One-page standardized report template
- Fields: model name, $\mathcal{R}$, $S_\text{local}$, $S_\text{global}$, $\lambda$, $\tau$, TAI, $\Delta$ vs reference, Convergence Regime
- LaTeX template in Appendix B
- Auto-generation script in bcct-tools

### 7.5 Quantitative Meta-Analysis
- Data extraction from 120+ papers (30-50 with sufficient quantitative data)
- Re-plot in BCCT coordinates: $\mathcal{R}$ (x) vs alignment (y), colored by $\tau$
- Statistical analysis: correlation, regression, threshold detection
- KEY FINDING (expected): alignment-bitrate relationship follows power law with saturation
- Phase diagram populated with real data points

---

## §8. Open Problems, Predictions, and Practitioner's Guide (~4 pages)

### 8.1 BCCT Hypotheses v1 (5 falsifiable predictions)

| ID | Prediction | Verification Protocol |
|----|-----------|----------------------|
| P1 | $\Delta > 2\mathcal{R}_\text{min} \Rightarrow \tau_\text{linear} < 0.5$ | Bitrate Sweep across 10 model pairs |
| P2 | $S_\text{local} \propto \log(\text{params})$ for same-objective models | Alignment measurement across 20+ model sizes |
| P3 | Generative latents have lower $S_\text{local}$ than discriminative for same dataset | Compare 10 generative + 10 discriminative models |
| P4 | TAI is better predicted by objective difference than architecture difference | ANOVA on TAI across controlled pairs |
| P5 | By 2028, vision-language-audio 3-way aligned latent achieves $S_\text{local} \geq 0.7 \times$ best pairwise | Track annually |

### 8.2 Open Problems
- Causal verification: does intervening on $\mathcal{R}$ change alignment? (UL makes this possible)
- Optimal transport in infinite-dimensional latent spaces
- Scaling laws for alignment: do they hold? saturate? exhibit phase transitions?
- Multilingual alignment: does BCCT generalize to non-English encoders?
- Video/3D/audio modalities: limited data in current meta-analysis

### 8.3 Practitioner's Guide
- Decision tree (Figure 7): "My embedding model was deprecated. Now what?"
- Industry pain points table with BCCT solutions
- Edge deployment guidelines: bitrate regime selection
- RAG system migration protocol using BCCT metrics
- BCCT-Hub: toolkit, benchmark, scorecard (pointers to repository)

---

## §9. Conclusion (~1 page)

- Restate thesis: convergence is bottleneck-gated; bitrate is the causal knob; transport probes what converges
- Recap contributions: vocabulary, taxonomies, protocols, meta-analysis, predictions, toolkit
- Call to action: adopt BCCT terminology and reporting standards
- Vision: toward a field where model compatibility is predicted, not discovered post hoc
- Link to BCCT-Hub for community contribution
