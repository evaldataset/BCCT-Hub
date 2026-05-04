# 7. Evaluation Protocols and Meta-Analysis

The claims of the BCCT framework are only as strong as the protocols used to test them.
This section defines three standardized evaluation protocols---Bitrate Sweep, Neighborhood-First Alignment, and Transport Stress Test---that together provide a reproducible, multi-resolution assessment of any representation pair.
We then introduce the BCCT Scorecard, a one-page reporting template designed to replace the current practice of ad-hoc metric selection, and present a quantitative meta-analysis of 120+ papers re-examined through the BCCT lens.


## 7.1 Protocol 1: Bitrate Sweep

The Bitrate Sweep isolates the effect of information density on alignment and transport by systematically varying the bottleneck within a fixed model family.
It is the most direct empirical probe of BCCT's central thesis: that bitrate causally controls representational convergence.

**Setup.**
Select a model family (e.g., DINOv2-ViT or UL encoder) and a reference evaluation dataset $\mathcal{D}$ (e.g., ImageNet-1K validation, 50K images).
Fix all hyperparameters except the bottleneck mechanism, which is swept across 5--7 levels using one or more of the following compression methods:

1. *Quantization*: encode the latent at 32, 16, 8, 4, 2, and 1 bit per dimension, using post-training quantization of the latent tensor.
2. *Rank reduction*: project the latent onto the top-$k$ principal components, for $k \in \{d, d/2, d/4, d/8, d/16\}$, where $d$ is the original dimensionality.
3. *Noise injection*: add isotropic Gaussian noise $\epsilon \sim \mathcal{N}(0, \sigma^2 I)$ for $\sigma \in \{0, 0.1, 0.3, 0.5, 1.0, 2.0\}$, degrading the signal-to-noise ratio.
4. *Token pruning* (for transformer encoders): retain $100\%, 75\%, 50\%, 25\%, 10\%$ of patch tokens by importance scoring \cite{bolya2023token}.
5. *Explicit bitrate control* (for UL): vary $\lambda(0)$ and $c_\text{lf}$ along the manufacturer's recommended schedule.

**Measurements at each level.**
For each bottleneck setting $b$, compute:
- $\mathcal{R}(b)$: Representation Bitrate, using the effective rank proxy for general models or bpd for probabilistic models.
- $S_\text{local}(b)$: null-calibrated mutual $k$-NN overlap against a reference encoder ($k = 10$, 1000 permutations).
- $\tau(b)$: Transport Linearity Score against the same reference, using the standardized MLP specification from \S2.2.
- $A_\text{down}(b)$: downstream accuracy on a standard probe task (linear classification or zero-shot retrieval).

**Output.**
Three characteristic curves, plotted with $\mathcal{R}$ on the horizontal axis (log scale):

1. **R-alignment curve**: $\mathcal{R}$ vs. $S_\text{local}$. Expected shape: monotonic increase with possible saturation at high $\mathcal{R}$.
2. **R-transport curve**: $\mathcal{R}$ vs. $\tau$. Expected shape: monotonic increase, with a sharper saturation threshold where linear transport becomes sufficient.
3. **R-downstream curve**: $\mathcal{R}$ vs. $A_\text{down}$. Expected shape: concave, with diminishing returns at high $\mathcal{R}$.

The slope and saturation point of these curves are the primary diagnostics.
A steep R-alignment curve that saturates early indicates that convergence requires relatively little information; a gradual curve that never saturates suggests that convergence is capacity-hungry and possibly unreachable at practical bitrates.

**Calibration.**
Each compression method introduces method-specific distortions (quantization noise differs from rank reduction error).
To ensure that the R-alignment relationship is robust to the choice of compression method, we recommend running the sweep with at least two methods and reporting the agreement between the resulting curves.
If the curves diverge, the relationship is method-dependent rather than intrinsic to the bitrate, and conclusions should be tempered accordingly.


## 7.2 Protocol 2: Neighborhood-First Alignment

The Neighborhood-First Alignment protocol addresses the metric fragility problem identified by the Aristotelian critique \cite{groger2026aristotelian} and the neuroscience RSA literature \cite{soni2024metric}: different metrics give different answers about the same representations.
Rather than advocating for a single metric, BCCT standardizes a two-metric protocol that disambiguates local from global alignment and reports their ratio.

**Setup.**
Given two encoders $f_A$ and $f_B$ and a shared evaluation dataset $\mathcal{D}$ ($N \geq 5000$ samples), encode all samples in both spaces to obtain representation matrices $Z_A, Z_B \in \mathbb{R}^{N \times d}$.

**Step 1: Local alignment.**
Compute the mutual $k$-NN overlap between $Z_A$ and $Z_B$ for $k = 10$:
$$S_\text{raw}(A, B; k) = \frac{1}{N} \sum_{i=1}^{N} \frac{|\mathcal{N}_k^A(i) \cap \mathcal{N}_k^B(i)|}{k}$$
where $\mathcal{N}_k^A(i)$ denotes the set of $k$ nearest neighbors of point $i$ in representation space $A$.

Apply null calibration: generate 1000 random permutations $\pi_1, \ldots, \pi_{1000}$ of the sample indices, and for each permutation $\pi_j$, compute $S_\text{raw}(A, B_{\pi_j}; k)$ where $B_{\pi_j}$ is the representation matrix with rows permuted by $\pi_j$.
The null-calibrated score is:
$$S_\text{local}(A, B; k) = \frac{S_\text{raw} - \mu_\text{null}}{\sigma_\text{null}}$$
reported as a $z$-score.
A $z$-score above 3.0 indicates alignment significantly above chance; below 3.0 is not reliably distinguishable from spurious correlation.

**Step 2: Global alignment.**
Compute linear CKA between centered, unit-normalized representation matrices:
$$S_\text{global}(A, B) = \text{CKA}(\bar{Z}_A, \bar{Z}_B)$$
where $\bar{Z}_X$ denotes centered and column-normalized $Z_X$.
CKA is computed as the RV coefficient between the kernel matrices $K_A = \bar{Z}_A \bar{Z}_A^T$ and $K_B = \bar{Z}_B \bar{Z}_B^T$.

**Step 3: Alignment Locality.**
$$\lambda(A, B; k) = \frac{S_\text{local}(A, B; k)}{S_\text{global}(A, B)}$$
with the interpretation defined in \S2.3.
Note that since $S_\text{local}$ is a $z$-score and $S_\text{global}$ is a similarity coefficient, $\lambda$ is dimensionless but not bounded to $[0, 1]$.
In practice, $\lambda$ values range from 0.3 (inflated global, low real local structure) to 5.0+ (strong local alignment with incoherent global geometry).

**Interpretation guide.**

| $S_\text{local}$ $z$-score | $S_\text{global}$ (CKA) | $\lambda$ | Regime | Practical meaning |
|:--:|:--:|:--:|:--:|---|
| $< 3$ | Low | --- | Collapsed or Divergent | No meaningful alignment; stitching will fail |
| $> 5$ | Low ($< 0.5$) | $> 2$ | Local-Only | Neighborhoods align, but global geometry diverges; nonlinear transport may work |
| $> 5$ | High ($> 0.7$) | $\approx 1$ | Convergent | Full alignment; linear transport likely to succeed ($\tau > 0.9$) |
| $< 3$ | High ($> 0.7$) | $< 0.5$ | Inflated | Metric artifact---global CKA is confounded by scale; do not trust |

The "Inflated" row is a critical diagnostic: it identifies cases where CKA alone would suggest high alignment, but null-calibrated local metrics reveal that the alignment is artifactual.
BCCT mandates that any paper reporting representational alignment include both $S_\text{local}$ and $S_\text{global}$ to avoid this pitfall.

**Sensitivity analysis.**
The protocol should be repeated with $k \in \{5, 10, 20, 50\}$ to assess sensitivity to neighborhood size.
If $S_\text{local}$ varies dramatically with $k$, the alignment is scale-dependent and should be reported as such.


## 7.3 Protocol 3: Transport Stress Test

The Transport Stress Test evaluates cross-model compatibility at the functional level (Level 2 equivalence) by fitting transport maps in both directions and varying the information gap between the two models.

**Setup.**
Select a pair of models $(A, B)$ and a probe task (e.g., linear classification on ImageNet-1K).
Using the Bitrate Sweep (Protocol 1), obtain representations of model $A$ at 5--7 bitrate levels $\{b_1, \ldots, b_L\}$, while keeping model $B$ at its native (uncompressed) bitrate.

**Step 1: Bidirectional transport.**
For each bitrate level $b_l$ of model $A$:
- Fit $\mathcal{M}_\text{linear}(A_{b_l} \to B)$ and $\mathcal{M}_\text{best}(A_{b_l} \to B)$.
- Fit $\mathcal{M}_\text{linear}(B \to A_{b_l})$ and $\mathcal{M}_\text{best}(B \to A_{b_l})$.
- Evaluate downstream performance in both the target space (using a frozen probe head trained in that space).

**Step 2: Compute BCCT metrics.**
For each level:
$$\tau(A_{b_l}, B) = \frac{\text{Perf}(\mathcal{M}_\text{linear}(A_{b_l} \to B))}{\text{Perf}(\mathcal{M}_\text{best}(A_{b_l} \to B))}$$
$$\text{TAI}(A_{b_l}, B) = \frac{|\text{Perf}(A_{b_l} \to B) - \text{Perf}(B \to A_{b_l})|}{\max(\text{Perf}(A_{b_l} \to B), \text{Perf}(B \to A_{b_l}))}$$
$$\Delta(A_{b_l}, B) = |\mathcal{R}(A_{b_l}) - \mathcal{R}(B)|$$

**Step 3: Populate the Phase Diagram.**
Each $(b_l, \text{model pair})$ combination produces one data point in the BCCT Phase Diagram with coordinates $(\mathcal{R}, S_\text{local}, \tau)$.
Plotting all points across multiple model pairs and bitrate levels produces an empirical Phase Diagram that can be compared to the theoretical predictions.

**Expected patterns.**
- $\tau$ should decrease monotonically as $\Delta$ increases (the core BCCT thesis).
- TAI should increase with $\Delta$ (larger information gaps create larger directional asymmetry).
- At the native bitrate ($\Delta \approx 0$), $\tau$ reflects the intrinsic compatibility of the two models (controlled by objectives, architecture, and data).
- The transition from Convergent to Local-Only regime should occur at a characteristic $\Delta_\text{crit}$, which we hypothesize (P1, \S8) to be approximately $2\mathcal{R}_\text{min}$.

**Diagnostic value.**
The Transport Stress Test provides the most actionable output of the three protocols.
Given a prospective model pair, a practitioner can: (1) run the stress test, (2) identify the regime, and (3) select the appropriate transport strategy (linear adapter, MLP adapter, or full re-embedding).
The cost is moderate: fitting and evaluating 5--7 × 2 × 2 = 20--28 transport maps, each of which takes minutes on a single GPU.


## 7.4 The BCCT Scorecard

The protocols above generate a rich set of measurements.
The BCCT Scorecard compresses these into a standardized one-page report that can be included in any paper or technical document as a supplementary table.

**Required fields:**

| Field | Source | Description |
|-------|--------|-------------|
| Model name / version | --- | Unambiguous identifier (architecture + checkpoint) |
| $\mathcal{R}$ | Protocol 1 or native | Representation Bitrate (bpd or effective rank) |
| $S_\text{local}$ ($z$-score) | Protocol 2 | Null-calibrated mutual $k$-NN overlap vs. reference |
| $S_\text{global}$ (CKA) | Protocol 2 | Linear CKA vs. reference |
| $\lambda$ | Protocol 2 | Alignment Locality ratio |
| $\tau$ | Protocol 3 | Transport Linearity Score vs. reference |
| TAI | Protocol 3 | Transport Asymmetry Index (with direction) |
| $\Delta$ vs. reference | --- | Bottleneck Mismatch relative to standard reference encoder |
| Convergence Regime | Classification | Collapsed / Local-Only / Convergent / Divergent |
| Reference encoder | --- | Standard reference used (default: CLIP-ViT-L/14) |

**Design principles.**
The Scorecard follows the benchmark design principles identified by community experience \cite{bansal2021stitching, prh2024}: (i) *zero-barrier entry*---any researcher with a trained encoder and a GPU can fill out the card in under 2 hours; (ii) *one-number summary*---the Convergence Regime label provides an at-a-glance classification; (iii) *decomposable*---practitioners who need finer detail can inspect any individual field.

**Reference encoder selection.**
BCCT-Hub ships with pre-computed reference representations for CLIP-ViT-L/14 on ImageNet-1K validation, enabling any user to compute their Scorecard without training a reference model.
We recommend CLIP-ViT-L/14 as the default reference because it is (i) widely available, (ii) reasonably representative of high-capacity contrastive encoders, and (iii) already used as a reference in multiple prior studies \cite{prh2024, aligned_sae2026}.
For domain-specific applications (medical, audio, remote sensing), community-maintained domain reference encoders can be registered in BCCT-Hub.

**Auto-generation.**
The `bcct-tools` package provides a `scorecard` command that takes an encoder, a dataset, and a reference, computes all fields, and outputs a LaTeX table ready for inclusion in a paper (Appendix B template).


## 7.5 Quantitative Meta-Analysis

The meta-analysis is the empirical backbone of the BCCT framework.
We re-extract quantitative metrics from 120+ papers across the nine categories surveyed in \S3--\S6, re-normalize them into BCCT coordinates, and analyze the resulting dataset for patterns invisible in any individual study.

**Data extraction.**
From each paper, we extract (where reported): model architecture, training objective, dataset, latent dimensionality, any reconstruction or generation quality metric (FID, rFID, PSNR, FVD), any alignment metric (CKA, mutual $k$-NN, Procrustes distance, RSA), any transport metric (stitching accuracy, retrieval recall), and any bitrate-related quantity (bpd, codebook size, effective rank, compression ratio).
For papers that do not report bitrate directly, we estimate $\mathcal{R}$ from architectural parameters: $\mathcal{R}_\text{est} = \log_2(d_\text{latent}) \cdot (b_\text{precision} / 32)$ for continuous latents, and $\mathcal{R}_\text{est} = \log_2(|\mathcal{C}|)$ for discrete tokenizers.
These estimates are coarse but sufficient for the log-scale analysis.

Of the 120+ papers surveyed, approximately 30--50 report sufficient quantitative data for inclusion in the meta-analysis.
The remainder are included in the qualitative survey but cannot be placed quantitatively in the Phase Diagram.

**Re-plotting in BCCT coordinates.**
All extracted data points are plotted in a unified coordinate system:
- *Horizontal axis*: $\mathcal{R}$ (log scale, bits/dim).
- *Vertical axis*: alignment metric (normalized to $[0, 1]$, using the best available metric---mutual $k$-NN preferred, CKA as fallback, stitching accuracy as Level 2 proxy).
- *Color*: $\tau$ when available, or estimated from the transport map class used (identity $\to \tau \approx 1$, Procrustes $\to \tau > 0.9$, MLP $\to \tau$ from reported performance gap).
- *Symbol*: Convergence Regime (inferred from available data).

**Statistical analysis.**
We fit the alignment-bitrate relationship with three candidate models:
1. **Power law**: $S \sim \mathcal{R}^\alpha$, motivated by scaling laws in deep learning.
2. **Logarithmic**: $S \sim \beta \log(\mathcal{R}) + \gamma$, motivated by information-theoretic diminishing returns.
3. **Sigmoid**: $S \sim \frac{S_\max}{1 + e^{-\kappa(\mathcal{R} - \mathcal{R}_0)}}$, motivated by a phase transition at a critical bitrate.

Model selection uses BIC (Bayesian Information Criterion), and we report 95\% confidence bands from bootstrapped fits.
We also perform threshold detection: using a piecewise-linear fit, we estimate the critical bitrate $\mathcal{R}_\text{crit}$ below which alignment drops sharply, and the saturation bitrate $\mathcal{R}_\text{sat}$ above which alignment no longer improves.

**Expected findings.**
Based on preliminary analysis of the literature:
1. *The alignment-bitrate relationship follows a sigmoid with a phase transition.* Below $\mathcal{R}_\text{crit} \approx 2$ bpd, alignment is near chance. Above $\mathcal{R}_\text{sat} \approx 8$ bpd, alignment saturates. The transition zone ($2$--$8$ bpd) is where most design choices have the largest impact.
2. *Alignment scales logarithmically with model parameters at fixed objective.* This is Hypothesis P2 (\S8), and the meta-analysis provides the first aggregate test.
3. *Generative latents show systematically lower alignment than discriminative latents at matched bitrate.* This is Hypothesis P3, reflecting the additional per-instance commitments that generative models must make.
4. *Transport asymmetry correlates more strongly with objective difference than with architectural difference.* This is Hypothesis P4, testable by grouping model pairs by objective similarity versus architecture similarity and comparing TAI distributions.

**Phase Diagram population.**
The culmination of the meta-analysis is a populated BCCT Phase Diagram (Figure 1)---the iconic figure of this paper.
Each data point represents one model (or model pair) positioned by its bitrate and alignment, with color and symbol encoding transport properties and regime classification.
The diagram serves three purposes: (i) it visualizes the regime structure that BCCT proposes, (ii) it identifies under-explored regions where future work should focus (notably the high-$\mathcal{R}$, Divergent region and the low-$\mathcal{R}$, transport boundary), and (iii) it provides a navigational tool for practitioners who want to know which models are compatible with their existing systems.

**Limitations.**
The meta-analysis has inherent limitations that we acknowledge explicitly:
- *Heterogeneous metrics*: papers use different alignment metrics, evaluated on different datasets, with different preprocessing. Our normalization procedure reduces but does not eliminate this heterogeneity.
- *Publication bias*: papers that find no alignment or failed stitching are less likely to report quantitative results. The meta-analysis is biased toward positive results.
- *Bitrate estimation uncertainty*: for papers without explicit bitrate reporting, our estimates are coarse (within an order of magnitude). We address this by conducting sensitivity analyses: does the sigmoid fit change qualitatively when estimated bitrates are perturbed by $\pm 50\%$?
- *Cross-dataset comparisons*: alignment measured on ImageNet vs. on COCO vs. on domain-specific data may not be directly comparable. We stratify results by evaluation dataset where possible.

Despite these limitations, the meta-analysis provides the first attempt to place the fragmented convergence, latent design, and transport literatures onto a common quantitative footing.
We release the full extracted dataset and analysis scripts as part of BCCT-Hub to enable community correction and extension.
