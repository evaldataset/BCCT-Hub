# 5. Latent Space Design: The Bottleneck View

The previous section examined whether representations converge; this section examines *why* they do or do not, through the lens of latent space design.
Every generative or self-supervised model imposes constraints---explicit or implicit---on what information its latent representation can carry.
BCCT argues that understanding these constraints in terms of bitrate, and their consequences for transport, provides a more principled design framework than the current practice of optimizing reconstruction and generation metrics in isolation.


## 5.1 The Design Landscape

The past three years have seen rapid evolution in how latent representations are constructed for generative models.
We organize this evolution along two axes: the *encoding strategy* (what transforms input to latent) and the *generation strategy* (what models the latent distribution for sampling).

**Pixel-space VAEs** remain the backbone of most latent diffusion systems.
Stable Diffusion \cite{rombach2022ldm} uses a KL-regularized VAE with a spatial downsampling factor of $8\times$, producing latents at approximately 0.5--1.0 bpd (estimated from reconstruction distortion).
EQ-VAE \cite{eqvae2025} adds equivariance regularization, improving the smoothness of the latent space and yielding a $7\times$ speedup in downstream DiT training with only 5 epochs of fine-tuning.
The Programmable Prior framework \cite{fruytier2026sculpting} replaces KL regularization with MMD-based constraints, demonstrating that KL fails to enforce the aggregate posterior and proposing alternatives that enable unsupervised statistical independence and semi-supervised semantic alignment.

**Deep compression autoencoders** push the spatial compression ratio beyond what VAEs achieve.
DC-AE \cite{dcae2025} achieves $32\times$ spatial compression while maintaining reconstruction quality suitable for downstream generation.
This extreme compression corresponds to very low spatial bitrate but potentially high channel bitrate, creating a latent space that is compact but informationally dense per dimension---a favorable regime for transport, since low-dimensional spaces are easier to align.

**Representation autoencoders (RAE)** replace the pixel-space encoder with a frozen vision foundation model.
RAE \cite{rae2025} uses DINOv2 features as the encoding basis, producing semantically rich latents that accelerate DiT convergence by $5\times$ compared to pixel-VAE latents.
Scaling RAE to text-to-image generation \cite{rae_scale2026} confirms that foundation-model features provide a better starting point for diffusion than pixel-space compression.
FlatDINO \cite{calvo2026flatdino} compresses DINOv2 patch features to 32 tokens ($8\times$ sequence reduction, $48\times$ dimension reduction), achieving gFID 1.80 with $8\times$ fewer FLOPs.
The RAE line of work is significant for BCCT because it bridges discriminative and generative latent spaces: the encoder is a discriminative foundation model, but the latent is used for generation.

**Unified Latents (UL)** represent the current state of the art in flexible latent design.
Heek et al. \cite{ul2026} train an encoder, diffusion prior, and diffusion decoder jointly, exposing continuous control over information density via $\lambda(0)$ and $c_\text{lf}$.
At high bitrate ($\lambda(0) = 5$), UL produces latents that support FID 1.4 on ImageNet-512; at low bitrate, the latents degrade gracefully, with semantic structure preserved even as fine-grained details are lost.
UL also demonstrates that a single latent framework can handle images (FID 1.4) and video (FVD 1.3 on Kinetics-600) through appropriate encoder/decoder choices.

**Diffusion autoencoders** constitute a parallel approach that uses diffusion models as both encoder and decoder.
DiTo \cite{dito2025} demonstrates that simple L2 loss suffices for competitive tokenization when the model is scaled appropriately.
Flow-based alternatives \cite{sargent2025flow} use mode-seeking objectives for improved tokenization.


## 5.2 Bitrate as the Unifying Axis

Despite their architectural diversity, all of these systems can be understood through a common lens: the Representation Bitrate $\mathcal{R}$ of the latent space they produce.

**Explicit control: UL's bitrate knob.**
UL provides the clearest example of bitrate as a design variable.
The coefficient $\lambda(0)$ in the joint encoder-prior-decoder loss controls the trade-off between encoder expressiveness and prior compressibility.
High $\lambda(0)$ allows the encoder to produce rich, high-bitrate latents at the cost of a harder modeling problem for the prior.
Low $\lambda(0)$ forces the latent toward the prior distribution, reducing bitrate and sacrificing detail.
The low-frequency cutoff $c_\text{lf}$ provides a second knob: it controls which spatial frequencies are encoded in the latent, effectively partitioning the image's information into "latent" (preserved) and "residual" (modeled by the decoder) components.
Together, these controls trace an empirical rate-distortion curve: reconstruction quality degrades smoothly as $\mathcal{R}$ decreases.

**Implicit control: architectural constraints as bitrate proxies.**
For systems without explicit bitrate control, architectural choices serve as proxies:
- **Latent dimension** $d$: lower $d$ reduces the channel capacity, lowering $\mathcal{R}$. DC-AE's $32\times$ compression achieves extremely low spatial $\mathcal{R}$.
- **Codebook size** $|\mathcal{C}|$: in VQ-VAE and discrete tokenizers, $\mathcal{R} \leq \log_2 |\mathcal{C}|$ bits per token, providing a hard upper bound.
- **KL weight** $\beta$: in $\beta$-VAE, higher $\beta$ penalizes deviation from the prior more heavily, reducing $\mathcal{R}$.
- **Masking ratio**: in MAE-style encoders, higher masking ratios force the representation to be more predictive with less information, implicitly lowering $\mathcal{R}$.

**The reconstruction-generation trade-off.**
Yao and Wang \cite{yao2025recon_vs_gen} identify a fundamental tension: increasing the latent token dimension improves generation quality (lower FID) but *degrades* reconstruction quality (higher rFID).
This trade-off is a direct consequence of the rate-distortion curve: higher per-token bitrate supports more faithful generation sampling but also introduces reconstruction error from the decoder's finite capacity.
BCCT reframes this trade-off: the goal is not to minimize reconstruction error or generation error in isolation, but to produce latents at a bitrate that maximizes *transportability*---the ability to be used across models and tasks.


## 5.3 What Bitrate Controls: Theoretical Grounding

BCCT's central claim---that bitrate acts as a causal knob for convergence---requires theoretical grounding beyond empirical observation.
We draw on three complementary formal frameworks.

**Rate-distortion theory for representations.**
Pereg \cite{pereg2026representation} introduces an information-theoretic framework that directly formalizes the BCCT thesis.
She defines *representation rate* as the mutual information $I(X; Z)$ between input and latent, and derives fundamental limits on the reliability with which input-output information can be represented, determined by the *source entropy* $H(X)$.
Her key results are:
- *Representation capacity*: for a given encoder architecture, there is a maximum $I(X; Z)$ achievable.
- *Representation rate-distortion*: for a target distortion level $D$, there is a minimum representation rate $R(D)$ required to achieve it.
- These limits are *intrinsic* to the source distribution and independent of the downstream task.

For BCCT, this framework formalizes the intuition that bitrate is the fundamental constraint: no encoder can represent more information than $R(D)$ allows, and the source entropy places an absolute ceiling on what can be recovered.

**Geometric Information Bottleneck (GeoIB).**
The standard Information Bottleneck (IB) framework \cite{tishby2000information} requires estimating mutual information, which is notoriously difficult in high dimensions.
GeoIB \cite{geoib2026} sidesteps this problem entirely by showing that $I(X; Z)$ and $I(Z; Y)$ admit exact projection forms as minimal KL distances to independence manifolds.
The resulting regularization decomposes into two complementary terms:
- A *Fisher-Rao (FR) discrepancy* that measures distribution-level compression cost, matching KL divergence to second order while being reparameterization-invariant.
- A *Jacobian-Frobenius (JF) term* that measures geometry-level compression cost: the pullback volume expansion of the encoder, providing a local capacity bound on $I(X; Z)$.

For BCCT, GeoIB provides *measurable* bitrate proxies that do not require MI estimation: the FR term captures how much the latent distribution compresses the input distribution, and the JF term captures how much the encoder stretches the input space.
Together, FR + JF = total bitrate cost.

**MDL and singular learning theory.**
Minimum Description Length (MDL) formalizes the Occam's razor principle: the best model is the one that compresses the data most efficiently.
Recent work \cite{mdl_slt2025} extends MDL to singular models (neural networks with symmetries) via singular learning theory, showing that the *Local Learning Coefficient (LLC)*---a quantity measurable from training dynamics---is closely correlated with compressibility.
Models with lower LLC have simpler, more compressed representations.

For BCCT, LLC provides a *training-time proxy* for bitrate: as a network trains, its LLC tracks the compression of its internal representations.
The complexity dynamics of grokking \cite{grokking_complexity2025} demonstrate this connection: grokking (sudden generalization after prolonged memorization) corresponds to a compression phase where the network's intrinsic complexity drops sharply, exactly mirroring a transition from high to low effective bitrate.


## 5.4 Reframing the Design Objective

The standard approach to latent space design optimizes for a combination of reconstruction fidelity ($D$) and generation quality (FID, FVD).
BCCT proposes a third axis: *transportability*.

A transportable latent space is one whose representations can be mapped to other spaces with high $\tau$.
This requires:
1. **Sufficient bitrate** ($\mathcal{R} > R_\text{min}$) to encode the shared statistical structure that makes alignment possible.
2. **Structured compression**: the information that is retained must be organized in a way that is discoverable by simple (linear) maps. Unstructured high-bitrate representations may contain plenty of information but organize it in model-specific ways that resist transport.
3. **Compatible bottleneck type**: as Taxonomy 2 predicts, latents from the same bottleneck family transport more easily to each other.

This reframing suggests that evaluation of latent space quality should include transport metrics alongside reconstruction and generation metrics.
A latent space that achieves FID 1.4 but has $\tau < 0.5$ against standard encoders is, from the BCCT perspective, poorly designed: it encodes information in a way that is useful for one specific decoder but inaccessible to the broader model ecosystem.
Conversely, a latent space with FID 2.0 but $\tau > 0.9$ is more *useful* because its representations can be consumed by multiple downstream systems.

The BCCT Scorecard (\S7) operationalizes this perspective by requiring that latent space evaluations report $\tau$ against at least one reference encoder (e.g., CLIP-ViT-L) alongside standard quality metrics.
