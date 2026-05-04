# 3. Background and Taxonomy

Comparing latent representations across models requires a coordinate system---a set of axes along which differences can be measured and categorized.
The current literature lacks such a system: a paper on model stitching and a paper on VAE design may study the same underlying phenomenon (the transformability of compressed representations) without recognizing the connection.
This section introduces four orthogonal taxonomies that together span the space of design choices, similarity relationships, transport mechanisms, and failure modes.
We precede the taxonomies with a brief review of the foundational frameworks---PRH, UL, and model stitching---that motivate them.


## 3.1 Foundational Frameworks

**The Platonic Representation Hypothesis (PRH).**
Huh et al. \cite{prh2024} measure representational similarity across 78 vision models using mutual $k$-nearest neighbor overlap.
Their central finding is that models trained with different objectives (supervised, self-supervised, contrastive) on different datasets converge toward a shared statistical structure.
This convergence increases with model scale and data scale, suggesting that large-capacity models are drawn toward a common representation of reality's statistical regularities---a "Platonic" representation.
The PRH provides a descriptive framework but not a causal one: it documents convergence without explaining what drives it or what limits it.

**The Aristotelian Refinement.**
Gröger et al. \cite{groger2026aristotelian} apply permutation-based null calibration to the metrics used in PRH and show that network scale (depth and width) inflates similarity scores for CKA and SVCCA.
After calibration, global spectral similarity largely disappears.
What survives is *local neighborhood similarity*: nearby points in one representation tend to remain nearby in another.
This leads to the Aristotelian Representation Hypothesis: representations converge on local neighborhood structure, not on a global isometric geometry.
The distinction is not academic---it determines whether a simple linear map (Procrustes) will successfully transport one representation to another.

**Unified Latents (UL).**
Heek et al. \cite{ul2026} demonstrate that a diffusion prior trained jointly with encoder and decoder can produce latent spaces with continuously adjustable information density.
By varying the loss coefficient $\lambda(0)$ and the low-frequency cutoff $c_\text{lf}$, UL exposes an explicit *bitrate knob* that controls how much information from the input survives into the latent representation.
This is the first system that allows controlled causal intervention on information density, making it possible---in principle---to test whether bitrate *causes* the convergence patterns observed in PRH.
UL achieves state-of-the-art generation quality (FID 1.4 on ImageNet-512, FVD 1.3 on Kinetics-600) while enabling this control.

**Model Stitching.**
Bansal et al. \cite{bansal2021stitching} introduce the idea that if two models learn similar representations, a thin linear "stitching layer" between them should preserve downstream performance.
They observe an Anna Karenina effect: high-performing models are all alike in their representations, while low-performing models are each broken in their own way.
Subsequent work extends this paradigm: Relative Representations \cite{moschella2023relative} demonstrate zero-shot stitching via kernel-based bridges, Theseus \cite{theseus2026} transports task vectors across architectures via Procrustes alignment, and FuLA \cite{fula2025} quantifies functional similarity through stitching quality.
Critically, Almudévar and Ortega \cite{almudévar2026bridging} prove that stitching is *inherently asymmetric*: mapping $A \to B$ and mapping $B \to A$ are not equivalent operations, even when using the same map class.


## 3.2 Taxonomy 1: Levels of Equivalence

Not all forms of representational similarity are created equal.
Two representation spaces may share statistical properties (kernel structure) without sharing geometric structure (rotation/reflection), and they may share geometric structure without preserving semantic content (individual concept directions).
We organize these relationships into a four-level hierarchy, where each level imposes a strictly stronger condition than the one below it.

**Level 0: Statistical Equivalence.**
Two representations are statistically equivalent if their kernel matrices are similar: $\text{CKA}(K_A, K_B) > \theta$ for some threshold $\theta$.
This is the weakest level---it captures shared variance structure without requiring any correspondence between individual dimensions.
Most representation comparison studies, including the original PRH analysis, operate at this level.
The metric is informative but fragile: Gröger et al. show it is confounded by scale, and MKA \cite{islam2025mka} shows it is confounded by manifold geometry.

**Level 1: Geometric Equivalence.**
Two representations are geometrically equivalent if there exists an orthogonal transformation mapping one to the other with low residual: $\min_Q \|Z_B - Q Z_A\|_F$ is small relative to $\|Z_B\|_F$.
This is the standard assessed by Procrustes analysis and the level claimed by the original PRH.
Geometric equivalence implies that distances, angles, and volumes are preserved---a much stronger condition than statistical equivalence.
However, the Aristotelian critique shows that Level 1 is often an artifact of scale when assessed globally.
BCCT's Alignment Locality $\lambda$ distinguishes local geometric equivalence ($\lambda > 1$) from genuinely global geometric equivalence ($\lambda \approx 1$).

**Level 2: Functional Equivalence.**
Two representations are functionally equivalent if one can replace the other in a downstream pipeline without significant performance loss.
This is the level tested by model stitching: insert a transport map between encoder $A$ and the downstream head of model $B$, and measure whether task performance is preserved.
The Transport Linearity Score $\tau$ operates at this level.
Functional equivalence is *the most practically relevant* level---it directly determines whether model components are interchangeable---but it is task-dependent: two representations may be functionally equivalent for classification but not for generation.

**Level 3: Semantic Equivalence.**
Two representations are semantically equivalent if individual latent directions correspond across spaces: the direction encoding "color" in one space maps to the direction encoding "color" in the other.
This is the strongest level, recently probed by Aligned SAE \cite{aligned_sae2026}, which discovers bimodal atoms in CLIP that carry the entirety of cross-modal alignment signal, and by Class Vectors \cite{kim2025class}, which extract per-class directions that compose linearly.
Semantic equivalence implies that latent arithmetic (adding/subtracting concept directions) transfers across representations.
It is also the least explored level and the hardest to verify rigorously.

**Relationships.**
Level 3 $\Rightarrow$ Level 2 $\Rightarrow$ Level 1 $\Rightarrow$ Level 0, but the reverse implications do not hold.
High CKA (Level 0) does not guarantee stitchability (Level 2).
Successful stitching (Level 2) does not guarantee that concept directions are aligned (Level 3).
BCCT's vocabulary provides tools at each level: CKA and $S_\text{local}$ at Level 0--1, $\tau$ at Level 2, and TAI (which reveals asymmetry invisible at higher levels) as a cross-cutting diagnostic.


## 3.3 Taxonomy 2: Bottleneck Placement

Every learned latent representation is shaped by an information bottleneck---an architectural or objective-driven constraint that forces the representation to compress the input.
Where this bottleneck is placed in the pipeline fundamentally determines what kind of information survives and how the resulting latent space is structured.

**Encoder bottleneck.**
The information constraint is imposed in the encoder through dimensionality reduction or quantization.
VAEs impose a KL divergence penalty against a prior, forcing the latent distribution toward a simple (typically Gaussian) form and limiting the mutual information $I(X; Z)$.
VQ-VAEs quantize to a finite codebook, imposing a hard upper bound on bitrate equal to $\log_2(\text{codebook size})$ bits per token.
DC-AE \cite{dcae2025} pushes spatial compression to $32\times$, aggressively reducing the dimensionality while preserving perceptual quality.
These encoder bottlenecks produce latents whose bitrate is controlled primarily by architectural choices (latent dimension, codebook size, compression ratio).

**Prior bottleneck.**
The information constraint is imposed through a learned prior that models the latent distribution.
UL \cite{ul2026} trains a diffusion prior jointly with the encoder, and controls information density through the loss coefficient $\lambda(0)$ and the low-frequency cutoff $c_\text{lf}$.
The prior acts as a soft bottleneck: representations that deviate from the prior distribution incur higher loss, pushing the encoder to produce latents that are both informative and compressible.
RAE \cite{rae2025} uses a similar architecture with frozen foundation model encoders.
Prior bottlenecks offer the most fine-grained control over bitrate because the constraint is continuous and differentiable.

**Decoder bottleneck.**
The information constraint emerges from the decoder's capacity limitations.
Autoregressive decoders (as in Chameleon \cite{chameleon2024} and Transfusion \cite{transfusion2025}) process the latent sequentially, and the fixed vocabulary size imposes a bitrate ceiling per token.
Discrete token decoders face a fundamental rate-distortion trade-off: larger vocabularies support higher bitrate but are harder to model autoregressively.
The decoder bottleneck is less studied as a design lever compared to encoder and prior bottlenecks, but it implicitly shapes what information the encoder must retain.

**Implicit bottleneck.**
Self-supervised and contrastive objectives impose information constraints without an explicit bottleneck in the architecture.
DINO \cite{caron2021dino} uses self-distillation with momentum, and the EMA target acts as a soft constraint on representation complexity.
CLIP \cite{radford2021clip} uses contrastive loss, which implicitly encourages shared structure between modalities while discarding modality-specific information.
MAE \cite{he2022mae} uses masking, which forces the representation to be predictive despite missing information.
These implicit bottlenecks are the hardest to characterize in terms of $\mathcal{R}$, because no explicit rate term appears in the loss.
They are also the bottlenecks that produce the representations studied in PRH---making their characterization a key open problem.

**Cross-bottleneck transport.**
An important prediction of this taxonomy is that transport between representations from the *same* bottleneck type should be easier (higher $\tau$) than transport between different types.
A VAE latent and another VAE latent share structural assumptions (Gaussian prior, KL constraint) that facilitate linear mapping.
A VAE latent and a CLIP latent, by contrast, are shaped by fundamentally different pressures, and we predict lower $\tau$ and higher TAI for such cross-type pairs.


## 3.4 Taxonomy 3: Transport Map Family

Given two representation spaces $\mathcal{Z}_A$ and $\mathcal{Z}_B$, a *transport map* $\mathcal{M}: \mathcal{Z}_A \to \mathcal{Z}_B$ translates representations from one space to the other.
The choice of map class determines how much structure the mapping can exploit, and the Transport Linearity Score $\tau$ quantifies how much of the achievable quality is captured by the simplest (affine) class.

We organize map classes into a nested hierarchy of increasing expressiveness:

$$\text{Identity} \subset \text{Permutation} \subset \text{Orthogonal} \subset \text{Affine} \subset \text{MLP} \subset \text{Diffusion Bridge}$$

**Identity and permutation maps** ($0$ to $O(d)$ parameters) require no training data and test the strongest form of compatibility: are the representations already aligned, up to axis reordering?
Relative Representations \cite{moschella2023relative} effectively operate at this level by constructing a canonical basis from pairwise similarities.

**Orthogonal maps** ($d(d-1)/2$ parameters) preserve distances and angles, testing geometric isometry.
Procrustes alignment is the standard method: find $Q^* = \arg\min_Q \|Z_B - Q Z_A\|_F$ subject to $Q^T Q = I$.
Theseus \cite{theseus2026} demonstrates that Procrustes suffices for transporting task vectors across architectures of the same model family.

**Affine maps** ($d^2 + d$ parameters) allow scaling and translation in addition to rotation.
This is the "standard linear stitching" layer used in Bansal et al. \cite{bansal2021stitching} and constitutes $\mathcal{M}_\text{linear}$ in the definition of $\tau$.
Ridge regression and whitened CCA are common estimation methods.

**MLP maps** ($\sim 4d^2$ parameters for a 2-layer network) can capture nonlinear relationships.
When $\tau \ll 1$, the gap between affine and MLP performance reveals nonlinear structure in the cross-space relationship.
MLP maps are the standard $\mathcal{M}_\text{best}$ in the $\tau$ definition.

**Diffusion bridges** (arbitrarily many parameters) use generative models to transport entire distributions, not just individual points.
These are most relevant when the two spaces have very different structures (e.g., cross-modal transport from vision to language) and point-wise maps fail.
Score-based interpolation \cite{moreau2026probing} and flow matching \cite{hu2024latent} provide principled methods for distributional transport.

The practical utility of this hierarchy lies in its diagnostic power: if $\tau \approx 1$, there is no need for expensive nonlinear maps---the representations are already in approximate linear correspondence.
If $\tau$ drops at the affine level but recovers with an MLP, the relationship is nonlinear but low-rank.
If even MLPs fail, a distributional approach (diffusion bridge) may be necessary, or the representations may simply be incompatible.


## 3.5 Taxonomy 4: Asymmetry Sources

Cross-model transport is not symmetric: mapping $A$'s representations into $B$'s space ($A \to B$) and mapping $B$'s into $A$'s ($B \to A$) generally yield different performance.
The Transport Asymmetry Index (TAI) quantifies this imbalance, but understanding its *causes* requires decomposing asymmetry into four orthogonal sources.

**Capacity asymmetry** arises when the two models have different Representation Bitrates.
A model with higher $\mathcal{R}$ encodes information that the lower-$\mathcal{R}$ model simply does not have.
Transport from the lower-capacity model to the higher-capacity space ($\text{small} \to \text{large}$) can succeed---the larger space can accommodate the smaller representation---but the reverse direction loses information.
This is the most predictable source of asymmetry: $\Delta$ (Bottleneck Mismatch) is a direct proxy.

**Objective asymmetry** arises when two models are trained with different losses.
A contrastive model (CLIP) encodes cross-modal invariances that a purely generative model (SD-VAE) does not, and vice versa.
Transporting from the invariant space to the non-invariant space discards information that the target was not designed to represent.
We hypothesize (P4, \S8) that objective asymmetry is a stronger predictor of TAI than architecture asymmetry.

**Data asymmetry** arises when models are trained on different data distributions.
A model trained on ImageNet and one trained on medical images may have high $\mathcal{R}$ and similar architecture, yet their representations encode different statistical regularities.
Transport in either direction loses domain-specific information.

**Architecture asymmetry** arises from different inductive biases.
CNNs enforce spatial locality; ViTs operate globally via self-attention; MLP-Mixers use fixed spatial mixing.
These biases shape how information is organized within the latent space, even when the training data and objectives are identical.
Distillation dynamics research \cite{tian2026distillation} shows that ViTs and CNNs process information through fundamentally different regimes (U-shaped vs. monotonic information flow), suggesting that architectural asymmetry is more than a nuisance factor.

**Decomposing TAI.**
In practice, these sources co-occur, and isolating their individual contributions requires controlled experiments.
We recommend the following diagnostic protocol: (1) fix architecture and data, vary objective $\to$ isolate objective asymmetry; (2) fix objective and data, vary architecture $\to$ isolate architecture asymmetry; (3) fix objective and architecture, vary data $\to$ isolate data asymmetry; (4) fix all three, vary model scale $\to$ isolate capacity asymmetry.
The Transport Stress Test (\S7) implements a simplified version of this decomposition.
