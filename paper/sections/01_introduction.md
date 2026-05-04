# 1. Introduction

The representations learned by modern deep networks are converging.
Vision models trained on different datasets with different architectures produce internal representations that are more alike than different \cite{prh2024}.
Language models, despite vast differences in tokenization, scale, and training corpora, develop latent geometries that permit near-lossless linear translation \cite{chen2025transferring}.
Even across modalities---vision and language, audio and text---the latent spaces of independently trained models share enough structure to be stitched together with surprisingly simple transformations \cite{moschella2023relative, theseus2026}.
If this convergence is real, it has profound implications: interchangeable model components, zero-shot cross-model transfer, and a path toward understanding *what* neural networks learn, not merely *how well* they perform.

But the evidence is more fragile than it appears.
Recent work demonstrates that the standard metrics used to measure representational similarity---CKA, mutual $k$-nearest neighbors, RSA---are systematically confounded by network scale: increasing model depth or width inflates similarity scores even between unrelated representations \cite{groger2026aristotelian}.
After proper null calibration, much of the reported global convergence disappears.
What remains robust is *local* neighborhood structure: nearby points in one representation tend to remain nearby in another, even when global geometry diverges \cite{groger2026aristotelian, kapoor2025convergent}.
This distinction between Platonic convergence (a shared global geometry) and Aristotelian convergence (shared local neighborhoods) is not a technicality---it determines whether cross-model stitching will succeed or fail in practice.

Three research threads bear directly on this question, yet they have developed largely in isolation.

**Representation convergence.**
The Platonic Representation Hypothesis (PRH) argues that large-scale models, trained with diverse objectives on sufficiently rich data, converge toward a shared statistical model of reality \cite{prh2024}.
The Canonical Representation Hypothesis (CRH) provides a complementary account rooted in optimization geometry, showing that six alignment relations among representations, weights, and gradients universally govern feature formation \cite{crh2025}.
Controlled experiments---from synthetic city-coordinate worlds \cite{park2026convergent} to mixed-variant board games \cite{chawla2026metaothello}---confirm that multi-task training drives convergence, but also reveal that certain "divergent tasks" actively harm it.
The empirical picture is rich but lacks a causal mechanism: *why* do representations converge, and under what conditions does convergence break down?

**Latent space design.**
A parallel line of work engineers the latent spaces of generative models for reconstruction and generation quality.
Unified Latents (UL) demonstrates that a diffusion prior trained jointly with an encoder and decoder can produce latent spaces with continuously adjustable information density, achieving FID 1.4 on ImageNet-512 and FVD 1.3 on Kinetics-600 while exposing an explicit bitrate knob \cite{ul2026}.
Representation Autoencoders (RAE) replace pixel-space VAEs with vision foundation model encoders, producing semantically rich latents that accelerate diffusion training \cite{rae2025, rae_scale2026}.
Deep Compression Autoencoders push spatial compression to 32$\times$ while preserving reconstruction fidelity \cite{dcae2025}.
These systems achieve impressive results, but their design choices---continuous versus discrete, KL versus MMD versus diffusion prior, bits per dimension---remain guided by empirical tuning rather than theoretical principle.

**Cross-model transport.**
A third community asks whether the latent representations of independently trained models can be *connected*: translated, stitched, merged, or arithmetically combined.
Model stitching \cite{bansal2021stitching} introduced the idea that a thin linear layer can bridge two networks' internal representations.
Relative Representations \cite{moschella2023relative} showed that kernel-based bridges enable zero-shot latent communication without any paired training data.
More recently, Theseus \cite{theseus2026} transports task vectors across heterogeneous architectures via Procrustes alignment, and Aligned Sparse Autoencoders \cite{aligned_sae2026} demonstrate that bimodal subspaces carry the entirety of cross-modal alignment signal in CLIP.
These results suggest that cross-model transport quality is a sharper probe of representational similarity than any passive metric, yet the field lacks a unified account of *when* linear transport suffices, *why* it is asymmetric, and *what controls* its success or failure.

**The missing link.**
These three threads share a common substrate---the geometry, information content, and transformability of learned latent representations---yet no existing framework connects them.
Convergence research measures alignment but does not explain it causally.
Latent design controls information density but does not relate it to cross-model compatibility.
Transport research demonstrates stitching but cannot predict when it will succeed.
The result is a fragmented landscape where the same underlying phenomenon---the structure of learned representations under capacity constraints---is studied with different vocabularies, different metrics, and different evaluation protocols.

We propose **Bitrate-Constrained Convergence \& Transport (BCCT)**, a unified framework built on a single thesis: *representation convergence is an information-bottleneck phenomenon in which bitrate---the information density of the latent representation---acts as the causal variable controlling what information survives compression, and cross-model transport is the sharpest probe of what converges versus what does not.*
BCCT connects the three threads through a causal chain: capacity constraints determine retained information, which shapes local and global geometry, which in turn determines alignment metrics and stitchability.
The framework makes convergence regime-dependent rather than universal: a Phase Diagram indexed by bitrate and alignment reveals four distinct regimes (Collapsed, Local-Only, Convergent, Divergent), each with characteristic transport properties.
This information-theoretic lens draws on rate-distortion theory \cite{pereg2026representation}, geometric information bottleneck \cite{geoib2026}, and minimum description length principles \cite{mdl_slt2025} to ground the framework in formal tools, not just intuition.

The contributions of this paper are:

- **A formal vocabulary for latent representations.** We define and operationalize five quantities---Representation Bitrate, Transport Linearity Score, Alignment Locality, Transport Asymmetry Index, and Convergence Regime---designed to become standard reporting terms. We provide LaTeX macros for community adoption (\S2).

- **Four novel taxonomies.** We organize the field along four orthogonal axes: a Levels-of-Equivalence ladder, a Bottleneck Placement classification, a Transport Map Family spectrum, and an Asymmetry Source decomposition (\S3).

- **Three standardized evaluation protocols.** We propose the Bitrate Sweep, Neighborhood-First Alignment, and Transport Stress Test as reproducible protocols with precisely defined metrics (\S7).

- **A quantitative meta-analysis.** We re-extract and re-plot reported metrics from 120+ papers under BCCT coordinates, revealing empirical scaling laws and threshold effects invisible in the original publications (\S4, \S7).

- **Five falsifiable predictions.** We stake specific, testable claims---including a bitrate-mismatch threshold for linear transport failure and an alignment scaling law---framed as BCCT Hypotheses v1, with explicit verification protocols (\S8).

- **BCCT-Hub: a living repository.** We release an open-source toolkit (`bcct-tools`) with metric implementations, a mini benchmark (BCCT-Gym), a BCCT Scorecard template, and a curated, tagged bibliography---designed to grow as a community resource (\S7, \S8).

The paper proceeds as follows.
\S2 establishes the shared vocabulary that underpins the entire framework.
\S3 presents background and the four taxonomies.
\S4 synthesizes the convergence literature through the BCCT lens, including a cross-disciplinary bridge to neuroscience.
\S5 analyzes latent space design as a bottleneck-engineering problem.
\S6 examines cross-model transport, stitching, and their asymmetries.
\S7 defines the three evaluation protocols and presents the meta-analysis.
\S8 states the falsifiable predictions, open problems, and a practitioner's guide for industry adoption.
