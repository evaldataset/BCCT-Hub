# 2. A Shared Language for Latent Representations

A persistent obstacle to progress across the convergence, latent design, and transport literatures is the absence of shared terminology.
The same phenomenon is described differently depending on the community: a latent space designer speaks of "bits per dimension," a convergence researcher of "alignment score," and a stitching practitioner of "projection quality"---yet all three are probing the same underlying structure.
This section establishes a minimal, formally defined vocabulary of six quantities that we use throughout the paper and propose as a reporting standard for future work.

For each term, we provide (i) a formal definition, (ii) an operational measurement procedure, and (iii) a grounding example.
We also provide LaTeX macros (Appendix A) so that these terms can be adopted with consistent notation.


## 2.1 Representation Bitrate ($\mathcal{R}$)

**Definition.**
The *Representation Bitrate* of a latent code $z \in \mathbb{R}^d$ produced by encoder $f_\theta$ is the average mutual information between the input $x$ and the latent $z$, normalized by the latent dimensionality:

$$\mathcal{R}(f_\theta) = \frac{I(X; Z)}{d} \quad \text{[bits/dim]}$$

where $I(X; Z)$ denotes the mutual information between the input random variable $X$ and the encoded latent $Z = f_\theta(X)$.

In practice, exact mutual information is intractable for deep encoders.
We adopt three complementary proxy measurements, ordered by computational cost:

1. **Bits-per-dimension (bpd)** from the evidence lower bound (ELBO), when a probabilistic decoder is available. This is the standard measure in UL \cite{ul2026} and VAE-based systems.
2. **Effective rank** of the latent covariance matrix $\Sigma_Z$, defined as $\text{erank}(\Sigma_Z) = \exp(H(\sigma_1, \ldots, \sigma_d))$ where $H$ is the Shannon entropy of the normalized singular values \cite{roy2007effective}. Low effective rank relative to $d$ indicates information is concentrated in few dimensions.
3. **Rate-distortion proxy**: the reconstruction distortion $D$ at a given quantization level, tracing out an empirical $R(D)$ curve by sweeping quantization precision (32/16/8/4/2 bit).

**Grounding example.**
UL \cite{ul2026} trains latent spaces at controlled bitrates by varying the coefficient $\lambda(0)$ and the low-frequency cutoff $c_\text{lf}$.
At $\lambda(0) = 5$, the encoder produces latents at approximately 6 bpd with FID 1.4 on ImageNet-512.
Reducing $\lambda(0)$ compresses the latent to $\sim$2 bpd, degrading FID to approximately 3.0 but retaining most semantic structure as measured by linear probe accuracy.
The Representation Bitrate $\mathcal{R}$ tracks exactly this transition.


## 2.2 Transport Linearity Score ($\tau$)

**Definition.**
Given two encoders $f_A$ and $f_B$ producing latent spaces $\mathcal{Z}_A$ and $\mathcal{Z}_B$ over a shared evaluation dataset $\mathcal{D}$, the *Transport Linearity Score* is:

$$\tau(A, B; \mathcal{D}) = \frac{\text{Perf}(\mathcal{M}_{\text{linear}})}{\text{Perf}(\mathcal{M}_{\text{best}})}$$

where $\text{Perf}(\cdot)$ measures downstream task performance (e.g., classification accuracy, retrieval recall) when representations from $f_A$ are mapped to $f_B$'s space using map $\mathcal{M}$, and:
- $\mathcal{M}_{\text{linear}}$ is the best affine map (Procrustes, ridge regression, or whitened CCA);
- $\mathcal{M}_{\text{best}}$ is the best map from a richer family (2-layer MLP with ReLU, or higher).

$\tau \in [0, 1]$, where $\tau = 1$ means a linear map recovers all achievable transport quality, and $\tau \approx 0$ means the relationship is fundamentally nonlinear.

**Operational measurement.**
Partition $\mathcal{D}$ into train/test splits.
Fit $\mathcal{M}_{\text{linear}}$ (orthogonal Procrustes) and $\mathcal{M}_{\text{best}}$ (2-layer MLP, hidden dim = $2d$, trained for 1000 steps with Adam) on the train split.
Evaluate both on the test split using the same downstream metric.
Report $\tau$ and its 95\% bootstrap confidence interval over 5 random splits.

**Grounding example.**
Bansal et al. \cite{bansal2021stitching} show that stitching two ResNet-50 models trained with different random seeds yields $\tau \approx 0.95$---a thin linear layer suffices.
Stitching a ResNet-50 to a ViT-B/16 yields $\tau \approx 0.7$---linear maps capture most but not all of the cross-architecture relationship.
Stitching a text encoder to a vision encoder yields $\tau \approx 0.3$---the cross-modal gap requires nonlinear transport.


## 2.3 Alignment Locality ($\lambda$)

**Definition.**
*Alignment Locality* measures the ratio of local to global representational agreement between two encoders:

$$\lambda(A, B; k) = \frac{S_{\text{local}}(A, B; k)}{S_{\text{global}}(A, B)}$$

where:
- $S_{\text{local}}(A, B; k)$ is the *null-calibrated* mutual $k$-NN overlap \cite{prh2024, groger2026aristotelian}: the fraction of shared $k$-nearest neighbors in the two representation spaces, corrected by a permutation-based null distribution to remove scale confounds;
- $S_{\text{global}}(A, B)$ is the centered kernel alignment (CKA) \cite{kornblith2019similarity} between the full representation matrices.

$\lambda > 1$ indicates that local structure is better preserved than global geometry (Aristotelian convergence).
$\lambda \approx 1$ indicates that local and global agreement are commensurate (Platonic convergence).
$\lambda < 1$ indicates that global metrics are inflated relative to genuine local similarity---a common artifact of scale confounding \cite{groger2026aristotelian}.

**Operational measurement.**
Compute mutual $k$-NN overlap ($k = 10$) with permutation null calibration (1000 permutations) to obtain $S_{\text{local}}$.
Compute linear CKA on centered, unit-norm representation matrices to obtain $S_{\text{global}}$.
Report $\lambda$ and interpret: $\lambda > 1$ supports Aristotelian convergence; $\lambda \approx 1$ supports Platonic convergence.

**Grounding example.**
Gröger et al. \cite{groger2026aristotelian} demonstrate that for pairs of large vision models (DINOv2-ViT-L vs. CLIP-ViT-L), raw CKA suggests high global similarity ($S_{\text{global}} \approx 0.85$), but after null calibration the local score drops to $S_{\text{local}} \approx 0.45$, yielding $\lambda \approx 0.53 < 1$---indicating inflated global agreement.
For same-architecture pairs (DINOv2-ViT-B vs. DINOv2-ViT-L), $\lambda \approx 1.2$, suggesting genuine Aristotelian convergence.


## 2.4 Transport Asymmetry Index (TAI)

**Definition.**
The *Transport Asymmetry Index* quantifies the directional imbalance when mapping between two representation spaces:

$$\text{TAI}(A, B) = \frac{|\text{Perf}(A \to B) - \text{Perf}(B \to A)|}{\max(\text{Perf}(A \to B),\; \text{Perf}(B \to A))}$$

where $\text{Perf}(A \to B)$ denotes downstream performance when $A$'s representations are mapped into $B$'s space (using the same map class for both directions).

$\text{TAI} = 0$ indicates perfect symmetry.
$\text{TAI} \to 1$ indicates that transport works in one direction but fails catastrophically in the other.

**Operational measurement.**
For a fixed map class (e.g., orthogonal Procrustes), fit $A \to B$ and $B \to A$ maps on the same training data.
Evaluate each on the same test set using the same downstream metric (e.g., linear probe accuracy in the target space).
Report TAI and the direction of asymmetry ($A \to B$ or $B \to A$).

**Grounding example.**
Almudévar and Ortega \cite{almudévar2026bridging} formally establish that stitching is inherently asymmetric: a model with higher effective capacity can typically "absorb" the representations of a smaller model ($\text{Perf}(\text{small} \to \text{large})$ is high), but the reverse mapping loses information ($\text{Perf}(\text{large} \to \text{small})$ is lower).
In this case, $\text{TAI} > 0$, and the asymmetry direction is predictable from capacity difference.


## 2.5 Convergence Regime

**Definition.**
The *Convergence Regime* is a categorical label assigned to a pair of models based on their position in the BCCT Phase Diagram (Figure 1):

| Regime | Bitrate ($\mathcal{R}$) | Alignment ($S_{\text{local}}$) | Transport ($\tau$) | Interpretation |
|--------|:-----------------------:|:-----------------------------:|:------------------:|----------------|
| **Collapsed** | Low | Low | Low | Insufficient information; representations are too compressed to align or transport. |
| **Local-Only** | Medium | High local, low global | Medium | Aristotelian convergence: local neighborhoods align, but global geometry diverges. Linear transport partially works. |
| **Convergent** | High | High local and global | High | Platonic convergence: representations are near-isometric. Linear transport suffices. |
| **Divergent** | High | Low | Low | Task-specific or modality-specific representations that resist alignment despite high information content. |

**Operational classification.**
Compute $\mathcal{R}$ (or proxy), $S_{\text{local}}$ (null-calibrated mutual $k$-NN), and $\tau$ (transport linearity) for a model pair.
Assign the regime using the following decision boundaries (to be calibrated empirically in \S7):

- $\mathcal{R} < R_{\text{min}}$ $\Rightarrow$ **Collapsed**
- $\mathcal{R} \geq R_{\text{min}}$ and $\lambda > \lambda_{\text{thresh}}$ and $\tau < \tau_{\text{thresh}}$ $\Rightarrow$ **Local-Only**
- $\mathcal{R} \geq R_{\text{min}}$ and $S_{\text{local}} > S_{\text{thresh}}$ and $\tau \geq \tau_{\text{thresh}}$ $\Rightarrow$ **Convergent**
- $\mathcal{R} \geq R_{\text{min}}$ and $S_{\text{local}} < S_{\text{thresh}}$ $\Rightarrow$ **Divergent**

The thresholds $R_{\text{min}}$, $\lambda_{\text{thresh}}$, $\tau_{\text{thresh}}$, $S_{\text{thresh}}$ are determined from the meta-analysis (\S7) and reported with sensitivity analyses.

**Grounding example.**
Two DINOv2 models of different sizes: $\mathcal{R} \approx 8$ bpd, $S_{\text{local}} \approx 0.9$, $\tau \approx 0.95$ $\Rightarrow$ **Convergent**.
CLIP-ViT-L vs. Whisper-Large: $\mathcal{R} \approx 10$ bpd each, $S_{\text{local}} \approx 0.15$, $\tau \approx 0.2$ $\Rightarrow$ **Divergent** (cross-modal gap).
A heavily quantized (2-bit) ResNet vs. full-precision ResNet: $\mathcal{R} \approx 1$ bpd, $S_{\text{local}} \approx 0.3$, $\tau \approx 0.4$ $\Rightarrow$ **Collapsed**.


## 2.6 Bottleneck Mismatch ($\Delta$)

**Definition.**
The *Bottleneck Mismatch* between two encoders is the absolute difference in their Representation Bitrates:

$$\Delta(A, B) = |\mathcal{R}(f_A) - \mathcal{R}(f_B)|$$

This quantity captures the intuition that transport between representations at very different compression levels should be harder: the higher-bitrate representation contains information that simply does not exist in the lower-bitrate one, making faithful bidirectional transport impossible.

**Operational measurement.**
Compute $\mathcal{R}$ for each model using the same proxy method (bpd, effective rank, or R-D curve).
Report $\Delta$ in the same units.

**Grounding example.**
UL at $\lambda(0) = 5$ ($\mathcal{R} \approx 6$ bpd) versus a VQ-VAE with codebook size 1024 ($\mathcal{R} \approx 2$ bpd) yields $\Delta \approx 4$ bpd.
Our Hypothesis P1 (\S8) predicts that linear transport fails when $\Delta > \Delta_{\text{crit}}$, and the meta-analysis will estimate this critical mismatch.


## 2.7 Summary and Adoption

Table 1 summarizes the BCCT vocabulary.
We encourage authors to report these six quantities---or the subset relevant to their work---using the standardized BCCT Scorecard template (Appendix B).
The LaTeX macros `\repbitrate`, `\translin`, `\alignloc`, `\tai`, `\convreg`, and `\botmis` are provided in Appendix A for consistent notation.

| Symbol | Name | Range | Unit | Key Question |
|--------|------|-------|------|-------------|
| $\mathcal{R}$ | Representation Bitrate | $[0, \infty)$ | bits/dim | How much information survives compression? |
| $\tau$ | Transport Linearity Score | $[0, 1]$ | --- | Does a linear map suffice for cross-model transport? |
| $\lambda$ | Alignment Locality | $(0, \infty)$ | --- | Is convergence local (Aristotelian) or global (Platonic)? |
| TAI | Transport Asymmetry Index | $[0, 1]$ | --- | Is transport equally easy in both directions? |
| --- | Convergence Regime | \{C, L, V, D\} | --- | Where does this model pair sit in the Phase Diagram? |
| $\Delta$ | Bottleneck Mismatch | $[0, \infty)$ | bits/dim | How different are the information capacities? |
