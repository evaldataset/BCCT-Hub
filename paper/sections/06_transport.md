# 6. Cross-Model Transport: Stitching, Merging, and Arithmetic

If representation convergence determines *whether* two models have compatible internal languages, cross-model transport determines *how* to translate between them.
This section analyzes the full spectrum of transport methods through the BCCT lens, identifies the conditions under which simple maps suffice, and examines the inherent asymmetry that makes transport a richer probe of representational structure than any passive alignment metric.


## 6.1 The Transport Landscape

**Linear stitching.**
The simplest form of cross-model transport inserts a learned affine transformation between one model's representations and another model's downstream head.
Bansal et al. \cite{bansal2021stitching} demonstrate that a single linear layer suffices to stitch two independently trained classifiers with minimal accuracy loss, provided both are "good" models---an Anna Karenina effect where high-performing models are all alike.
Chen et al. \cite{chen2025transferring} extend this to language models, showing that affine mappings can transfer linear features across residual streams of different LLMs, enabling SAE transfer with 50\% FLOPs savings.

The practical appeal of linear stitching is enormous: if $\tau \approx 1$, we can swap encoder components without retraining downstream systems.
But when does this hold?
Our meta-analysis (\S7) identifies three conditions that jointly predict high $\tau$:
(i) low Bottleneck Mismatch $\Delta < \Delta_\text{crit}$,
(ii) compatible training objectives, and
(iii) sufficient representation capacity in both models.
When any condition is violated, $\tau$ drops and nonlinear transport becomes necessary.

**Orthogonal transport (Procrustes).**
A stricter constraint than arbitrary affine maps, orthogonal Procrustes alignment finds the rotation/reflection $Q^*$ that best maps one space to another while preserving all distances and angles.
Theseus \cite{theseus2026} demonstrates that Procrustes suffices for transporting *task vectors*---the difference between a base model and a fine-tuned model---across heterogeneous architectures (ViTs of different sizes, ResNets to ViTs).
The key insight is that task vectors, which live in the tangent space of the loss landscape, often have simpler structure than the representations themselves, making orthogonal transport more feasible.

Multi-Way Representation Alignment \cite{achara2026multiway} extends Procrustes to the multi-model case: Generalized Procrustes Analysis (GPA) jointly aligns $M \geq 3$ models to a shared coordinate system, enabling any-to-any retrieval.
This addresses a limitation of pairwise stitching: with $M$ models, pairwise alignment requires $O(M^2)$ maps, while GPA requires only $O(M)$.

**Training-free transport.**
A remarkable line of work achieves cross-model transport without any paired training data.
Relative Representations \cite{moschella2023relative} construct a canonical basis for each representation space using pairwise similarities to a set of *anchor points*, then translate between spaces by matching these relational structures.
This is effectively a Level 0 (statistical) transport: it exploits kernel structure rather than point-wise correspondence, and it works zero-shot across architectures and even across modalities.

The training-free approach is conceptually important because it demonstrates that *some* transport is possible purely from the structure of the representations, without learning any parameters.
In BCCT terms, training-free transport succeeds when the Convergence Regime is at least Local-Only: shared neighborhood structure provides enough signal for relational matching.

**Nonlinear transport.**
When linear maps are insufficient ($\tau \ll 1$), nonlinear transport maps---typically 2--4 layer MLPs---can capture more complex relationships.
FuLA \cite{fula2025} quantifies the gap between linear and nonlinear stitching as a measure of representational dissimilarity: a large $1 - \tau$ indicates nonlinear structure in the cross-space mapping.
The Invariance-Aware FuLA refinement \cite{ifula2026} adds forward and backward compatibility constraints to prevent the stitching map from exploiting training-set artifacts.

The 2-layer MLP serves as $\mathcal{M}_\text{best}$ in the BCCT framework's definition of $\tau$.
We standardize the MLP architecture (hidden dimension $= 2d$, ReLU activation, 1000 Adam steps, learning rate $10^{-3}$) to ensure comparability across studies.

**Distributional transport.**
For the most challenging cases---cross-modal transport, or stitching between representations in the Divergent regime---point-wise maps are inadequate because the two latent distributions have fundamentally different supports.
Diffusion bridges and flow matching provide distributional alternatives: they learn to transport the *distribution* $p(Z_A)$ to $p(Z_B)$ rather than mapping individual points.
SOTAlign \cite{sotalign2026} demonstrates that optimal transport can align independently trained vision and language models with limited paired data, using semi-supervised Sinkhorn iterations.
Moreau et al. \cite{moreau2026probing} introduce the "string method" for finding continuous paths between distributions in diffusion models, identifying three distinct interpolation regimes (generative transport, minimum-energy paths, and principal curves) with different quality-diversity trade-offs.


## 6.2 When Linear Suffices: Conditions and Thresholds

The question "when does a linear map suffice?" is central to the practical utility of representation convergence.
If $\tau$ is consistently high, model components are interchangeable; if $\tau$ varies unpredictably, convergence claims have limited practical value.

**Empirical conditions for high $\tau$.**
Synthesizing results across the stitching literature \cite{bansal2021stitching, chen2025transferring, theseus2026, fula2025}, we identify a conjunction of three conditions that reliably predicts $\tau > 0.9$:

1. **Matched bitrate**: $\Delta(A, B) < \Delta_\text{crit}$. When one model operates at much higher information density than the other, the linear map cannot compensate for the information gap. Our meta-analysis suggests $\Delta_\text{crit} \approx 2 \times \mathcal{R}_\text{min}$, though this threshold requires calibration per domain.

2. **Compatible objectives**: Models trained with similar losses (both contrastive, or both generative) develop representations with compatible structure. Cross-objective pairs (contrastive $\to$ generative) show consistently lower $\tau$ because different losses impose different invariances.

3. **Sufficient capacity**: Both models must have enough parameters to develop the representational structure that alignment requires. Very small models (< 10M parameters) often have idiosyncratic representations that resist alignment regardless of objective or data.

When all three conditions hold, $\tau$ is high and stable.
When one condition is violated, $\tau$ drops to the 0.5--0.8 range (Local-Only regime).
When two or more are violated, $\tau$ drops below 0.5 (Divergent regime).

**The linear sufficiency surface.**
Visualizing these conditions as a 3D surface (axes: $\Delta$, objective similarity, model capacity) partitions the space into regions where linear transport works and regions where it fails.
This surface is the practical core of the BCCT Phase Diagram: it tells practitioners whether a simple adapter will suffice or whether more expensive transport (or complete re-training) is required.


## 6.3 Transport Asymmetry

**Asymmetry is inherent, not artifactual.**
Almudévar and Ortega \cite{almudévar2026bridging} provide the formal foundation: stitching from $A$ to $B$ uses the "usable information" about the task that $A$'s representation provides, and this is not symmetric in general.
A representation that encodes fine-grained texture details can be mapped to a representation that ignores texture (the map simply discards the texture dimensions), but the reverse map cannot hallucinate texture information that was never encoded.

**Asymmetry is predictable.**
BCCT's four-source decomposition (Taxonomy 4) predicts the direction and magnitude of asymmetry:

*Capacity asymmetry* ($\Delta > 0$): the direction $\text{small} \to \text{large}$ almost always outperforms $\text{large} \to \text{small}$, because the larger space can accommodate the smaller representation's information without loss.
The TAI scales approximately linearly with $\Delta$ in our meta-analysis.

*Objective asymmetry*: contrastive models (CLIP) encode cross-modal invariances, while generative models (SD-VAE) encode per-modality details.
Mapping from CLIP to SD-VAE loses modality-specific details; mapping from SD-VAE to CLIP loses cross-modal structure.
The direction with lower loss depends on the downstream task.

*Data asymmetry*: models trained on broader data distributions are easier targets for transport (receiving representations from narrower-data models), because their latent spaces "cover" more of the representational manifold.

*Architecture asymmetry*: Tian et al. \cite{tian2026distillation} show that ViTs and CNNs have different information processing patterns (U-shaped vs. monotonic information flow across layers), creating a systematic asymmetry in feature distillation that also manifests in transport.

**Practical implications.**
The most important practical consequence of asymmetry is that *success in one direction does not guarantee success in the other*.
A practitioner who validates that Model A's representations work in Model B's pipeline must *separately* validate the reverse direction if bidirectional transport is needed.
The BCCT Scorecard requires reporting both $\text{Perf}(A \to B)$ and $\text{Perf}(B \to A)$, along with TAI, for exactly this reason.


## 6.4 Applications

**Model merging in latent space.**
LS-Merge \cite{lsmerge2026} demonstrates that merging models in latent space---rather than in weight space---overcomes the limitations of traditional weight averaging.
Weight-space merging suffers when models have very different weight magnitudes or when the loss landscape has high curvature between the two solutions.
Latent-space merging operates on the representations directly, using the transport maps analyzed in this section to combine information from multiple models.
BCCT provides the theoretical foundation: merging should succeed when the models are in the Convergent regime ($\tau > 0.9$) and fail when they are in the Divergent regime.

**Task vector transport.**
Theseus \cite{theseus2026} shows that the *difference* between a base model's and a fine-tuned model's representations (the "task vector") can be transported across architectures via Procrustes alignment.
This enables zero-shot transfer of capabilities: fine-tune a small model, extract the task vector, transport it to a larger model, and obtain the capability without training the larger model.
The success of this approach depends on $\tau$ between the base models---exactly the quantity BCCT defines and measures.

**Latent arithmetic.**
Aligned SAE \cite{aligned_sae2026} discovers that bimodal sparse autoencoder atoms in CLIP support vector arithmetic: adding or subtracting atom directions produces semantically meaningful edits that remain in-distribution.
Class Vectors \cite{kim2025class} extend this to classifiers, showing that per-class fine-tuning directions are intrinsically linear and orthogonal, supporting composable concept arithmetic (unlearning, domain adaptation, adversarial defense).
ConDA \cite{conda2025} adds a contrastive geometry layer to pretrained diffusion latents, enabling smooth interpolation, extrapolation, and counterfactual editing in a plug-and-play manner.

These applications share a common requirement: the arithmetic must be performed in a space where the relevant concepts are linearly represented (Level 3, semantic equivalence).
BCCT predicts that latent arithmetic transfers across models only when the models are in the Convergent regime *and* the relevant concept directions are preserved by the transport map---a condition testable by computing $\tau$ on concept-specific probes.

**Embedding migration.**
In industry, the most immediate application of cross-model transport is embedding migration: updating a deployed system's encoder model without re-processing the entire vector database.
As documented in \S8.3, embedding model deprecation events (e.g., Google's text-embedding-004 $\to$ gemini-embedding-001) affect millions of deployed systems.
BCCT's framework directly addresses this: compute $\tau$ between old and new encoders; if $\tau > 0.9$, a linear adapter suffices and re-embedding is unnecessary; if $\tau < 0.5$, full re-embedding is required; in between, a lightweight MLP adapter may bridge the gap.
The Transport Linearity Score thus becomes a *migration cost estimator*: higher $\tau$ means cheaper migration.
