# 4. Convergence: What Converges and What Doesn't

The question at the center of this paper is not *whether* representations converge, but *when*, *how much*, and *what controls it*.
This section synthesizes the empirical evidence for and against convergence, resolves apparent contradictions through the BCCT Phase Diagram, and establishes a cross-disciplinary bridge to neuroscience that deepens the theoretical foundations.


## 4.1 Evidence for Convergence

**Cross-architecture convergence in vision.**
The foundational evidence comes from PRH \cite{prh2024}, which measures mutual $k$-NN overlap across 78 vision models spanning supervised classifiers (ResNets, EfficientNets), self-supervised methods (DINO, MAE, JEPA), and contrastive models (CLIP).
The central finding is that models trained on sufficiently large datasets with sufficient capacity develop internal representations whose local neighborhoods are highly overlapping---despite differences in architecture, training objective, and data augmentation.
This overlap increases monotonically with model scale and data scale, suggesting an asymptotic attractor.

**Optimization-theoretic convergence.**
The Canonical Representation Hypothesis (CRH) \cite{crh2025} provides a complementary theoretical account.
Ziyin et al. show that six pairwise alignment relations among representations (R), weight matrices (W), and gradients (G) emerge universally during training.
These include neural collapse (R-R alignment), the neural feature ansatz (R-W alignment), and gradient-representation alignment (R-G alignment).
CRH unifies previously disparate phenomena (neural collapse, grokking) under a single optimization-geometric framework, arguing that convergence is driven by the structure of first-order optimization, not by any property specific to a particular architecture or objective.

**Controlled experimental verification.**
Park \cite{park2026convergent} constructs a controlled testbed using 5,075 cities with known ground-truth coordinates and seven geometric tasks (distance estimation, angle computation, etc.).
When networks are trained on multiple tasks simultaneously, their internal representations converge toward a shared geometric structure that preserves the true city coordinates---directly confirming the PRH's claim that multi-task training drives convergence toward a representation of underlying reality.
Similarly, Chawla et al. \cite{chawla2026metaothello} train transformers on mixed-variant Othello games and find that the models develop a shared board-state representation rather than maintaining separate representations for each variant.

**Cross-modal convergence.**
PRH also presents evidence that vision and language representations converge as models scale: the mutual $k$-NN overlap between DINOv2 and LLaMA representations (computed over shared concept sets) increases with model size.
This cross-modal convergence is more surprising than within-modal convergence, because vision and language models process fundamentally different input distributions.
Aligned SAE \cite{aligned_sae2026} identifies the structural mechanism: in CLIP, a small set of "bimodal atoms" in sparse autoencoders carry the entirety of the cross-modal alignment signal, and these atoms support vector arithmetic that transfers across modalities.

**Scale-invariant representation collapse.**
Billa \cite{billa2026anatomy} tracks 120+ capability emergence events across five model scales (405K--85M parameters) and three Pythia language models.
The finding is striking: scale-invariant representation collapse---where task-specific features compress to a low-dimensional subspace---precedes every emergence event, and the geometry of this collapse is preserved across a 210$\times$ parameter range.
This suggests that the compression dynamics driving convergence are universal and scale-independent.


## 4.2 Evidence Against Convergence

**Scale confounds the metrics.**
The Aristotelian critique \cite{groger2026aristotelian} is the most serious challenge to PRH.
Gröger et al. demonstrate that increasing model width artificially inflates CKA and SVCCA scores through a simple mechanism: higher-dimensional representations have more opportunities for spurious kernel alignment.
After applying permutation-based null calibration---shuffling the correspondence between data points and recomputing the metric to establish a chance-level baseline---much of the reported global convergence vanishes.
What remains is local neighborhood similarity: the $k$ nearest neighbors of a data point in one representation overlap with those in another representation above chance level.
This is a weaker claim than Platonic convergence (global geometric isometry), and BCCT captures this distinction through the Alignment Locality $\lambda$.

**Divergent tasks exist.**
Park's \cite{park2026convergent} controlled experiment reveals a dark side of multi-task training: certain "divergent tasks" actively harm the model's ability to integrate new entities during fine-tuning.
Adding these tasks to the multi-task training set *decreases* representational alignment with the ground-truth structure.
This contradicts a naive reading of PRH that "more tasks = more convergence" and suggests that task selection is a critical variable.

**Generative models diverge systematically.**
Dunlap et al. \cite{dunlap2025divergent} use CompCon, an evolutionary search algorithm, to discover that popular text-to-image models (PixArt-$\alpha$, Stable Diffusion 3.5) have *systematically* different representations for the same abstract concepts.
PixArt depicts "loneliness" as wet streets; Stable Diffusion 3.5 depicts "media professions" with a strong demographic bias.
These divergences are not random---they reflect consistent, model-specific biases that persist across prompts and seeds.
This evidence suggests that generative models, which must commit to specific visual instantiations of abstract concepts, may converge less than discriminative models that need only distinguish categories.

**Brain-DNN alignment plateaus.**
Linsley and Serre \cite{linsley2025better} demonstrate in *Trends in Cognitive Sciences* that brain-DNN alignment does not improve monotonically with model performance.
As DNNs achieve and surpass human-level accuracy, their internal representations diverge from human neural representations.
The implication is that convergence between artificial and biological systems has a ceiling, and pushing performance beyond that ceiling may actively harm representational alignment---a pattern inconsistent with unbounded Platonic convergence.

**Distillation destroys linear properties.**
Nielsen et al. \cite{nielsen2026logit} show that KL-based knowledge distillation can match a teacher's predictions while destroying the linear recoverability of features in the student's representation.
The student's logit distances bound representational similarity, but this bound is loose: students can achieve low KL divergence from the teacher while having representations from which simple linear probes cannot extract the same features.
This challenges the assumption that functionally similar models have similar representations (Level 2 $\not\Rightarrow$ Level 1 in our taxonomy).


## 4.3 BCCT Resolution: Convergence is Regime-Dependent

The apparent contradiction between Sections 4.1 and 4.2 dissolves when convergence is viewed as regime-dependent rather than universal.
The BCCT Phase Diagram (Figure 1) organizes these findings by mapping each piece of evidence to a specific region of the (Representation Bitrate $\mathcal{R}$, Alignment $S_\text{local}$, Transport Linearity $\tau$) space.

**Collapsed regime** (low $\mathcal{R}$, low $S_\text{local}$, low $\tau$).
When the information bottleneck is too tight, representations contain too little information to exhibit meaningful alignment or transport.
Heavily quantized models (2-bit), aggressively compressed autoencoders, and early layers of deep networks that have not yet extracted semantic features fall into this regime.
Alignment metrics hover near chance level, and transport maps fail because there is no shared structure to exploit.

**Local-Only regime** (medium $\mathcal{R}$, high local $S_\text{local}$ but low global, medium $\tau$).
This is the regime described by the Aristotelian Representation Hypothesis.
Representations preserve local neighborhood structure---nearby points in one space are nearby in the other---but global geometry diverges.
This occurs when models have sufficient capacity to extract local features but are shaped by different objectives or data distributions that impose different global organizations.
Linear transport partially works ($\tau$ in the range 0.5--0.8) because local neighborhoods are preserved, but full reconstruction of global structure requires nonlinear maps.
Most cross-architecture pairs (e.g., ResNet vs. ViT trained on the same data with the same objective) fall into this regime.

**Convergent regime** (high $\mathcal{R}$, high $S_\text{local}$ and $S_\text{global}$, high $\tau$).
This is the Platonic regime, where representations are near-isometric and linear transport suffices ($\tau > 0.9$).
Same-architecture pairs of different sizes (DINOv2-ViT-B vs. DINOv2-ViT-L), models trained with the same objective on overlapping data, and multi-task models on controlled tasks \cite{park2026convergent} occupy this regime.
The conditions for Convergent regime are: high bitrate, matched (or compatible) training objectives, and sufficient capacity in both models.

**Divergent regime** (high $\mathcal{R}$, low $S_\text{local}$, low $\tau$).
This is the regime where models have plenty of information capacity but their representations are organized around different axes.
Cross-modal pairs (vision vs. language), generative models with systematic biases \cite{dunlap2025divergent}, and models trained with "divergent tasks" \cite{park2026convergent} fall here.
High bitrate is necessary but not sufficient for convergence---the representations must also be shaped by compatible pressures.

**The causal chain.**
BCCT proposes that the path through these regimes follows a causal chain:

$$\text{Bottleneck constraints} \to \mathcal{R} \to \text{Retained information} \to \text{Local/global geometry} \to S_\text{local}, \lambda \to \tau, \text{TAI}$$

Bitrate is the first link in this chain: without sufficient information, convergence cannot occur (Collapsed $\to$ impossible).
With sufficient bitrate, the training objective determines whether the retained information produces aligned geometry (Convergent) or orthogonal geometry (Divergent).
The Transport Linearity Score $\tau$ is the final observable: it integrates all upstream factors into a single, actionable number.


## 4.4 A Bridge to Neuroscience

The question of whether independently trained systems converge on shared representations is not new---it has been studied in computational neuroscience for decades under the banner of Representational Similarity Analysis (RSA) \cite{kriegeskorte2008representational}.
The parallels between the ML and neuroscience literatures are deep enough to enrich both, and shallow enough that they are frequently overlooked.
We highlight four connections that bear directly on the BCCT framework.

**Metric fragility is universal.**
Soni et al. \cite{soni2024metric} (Kording lab, UPenn) demonstrate that the choice of similarity metric---linear predictivity, RSA, Procrustes---significantly affects which DNN layers are judged to align with which brain areas, and which models are ranked as "most brain-like."
This finding mirrors the Aristotelian critique \cite{groger2026aristotelian} exactly: metric choice drives conclusions about alignment.
BCCT's response is the same in both domains: report multiple metrics (at minimum $S_\text{local}$, $S_\text{global}$, and $\lambda$), apply null calibration, and be explicit about what each metric measures.

**Manifold capacity quantifies information density.**
Wakhloo et al. \cite{wakhloo2026manifold} (Nature Neuroscience, 2026) analyze neural population geometry and show that *manifold capacity*---a geometric quantity measuring how many linearly separable categories a representation can support---is the natural measure of representational efficiency in biological neural circuits.
This is the neuroscience analogue of Representation Bitrate $\mathcal{R}$: both capture how much task-relevant information a fixed-dimensional representation encodes.
The parallel suggests that BCCT's bitrate-centric framework is not an arbitrary choice but reflects a computational principle shared by biological and artificial systems.

**Convergence crystallizes early.**
Kapoor et al. \cite{kapoor2025convergent} demonstrate that nearly all representational alignment between independently trained DNNs crystallizes within the first training epoch.
This alignment is driven by shared input statistics and architectural biases, not by the final converged solution.
The implication for BCCT is that the convergence measured by PRH may be primarily a property of the *data distribution* filtered through *architectural priors*, rather than a deep property of the learned function.
If this interpretation is correct, models trained on very different data distributions should show much lower alignment even at matched capacity---a prediction testable within the BCCT framework.

**Better performance does not mean better alignment.**
Linsley and Serre \cite{linsley2025better} show that as DNN performance surpasses human performance, brain-DNN alignment decreases.
This decoupling between task performance and representational alignment suggests that convergence has a *capacity ceiling*: beyond a certain level of performance, additional capacity is used for task-specific optimization that diverges from the shared structure.
In BCCT terms, this corresponds to a transition from the Convergent to the Divergent regime at very high $\mathcal{R}$---an intriguing possibility that the Phase Diagram may have a *re-entrant* boundary, where increasing bitrate beyond a threshold pushes representations *away* from convergence.
