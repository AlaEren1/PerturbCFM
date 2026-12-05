# `PerturbCFM`: Master Architectural & Engineering Specification

> **Project Scope:** Research-grade Virtual Cell sub-module for **Genetic Perturb-seq** (single-gene CRISPRi/CRISPRko and combinatorial CRISPRa epistasis screens, e.g., *Norman et al., Science 2019*; *Replogle et al., Cell 2022*).  
> **Core Paradigm:** Prior-Graph-Conditioned Minibatch Optimal Transport Conditional Flow Matching (`OT-CFM`) on a Count-Aware Negative Binomial Latent Manifold.

---

## 1. Biological Motivation & Core Bottlenecks Addressed

Modern single-cell perturbation benchmarks (*Ahlmann-Eltze et al., Nature Methods 2025*; Arc Institute's *PIE* & `cell-eval`) have exposed three fundamental failure modes in deep learning models for transcriptional response prediction:

1. **Destructive, Unpaired Measurements:** Single-cell RNA-seq (scRNA-seq) destroys cells upon lysis. True cell-level counterfactual pairs $(\mathbf{x}_0^{(i)}, \mathbf{x}_1^{(i)})$ are physically unobservable; experiments yield only unpaired empirical distributions $\mathbb{P}_0$ (non-targeting control guides) and $\mathbb{P}_p$ (CRISPR perturbation $p$).
2. **Count Sparsity & Mean-Variance Coupling:** Raw UMI counts follow overdispersed Poisson-Gamma (Negative Binomial) sampling where variance scales non-linearly with mean expression ($\mu_g + \theta_g^{-1}\mu_g^2$) and inversely with guide cell recovery $N_p$. Naive Euclidean MSE in log-expression space conflates technical dropout with biological downregulation and inflates noise on fitness-depleting knockouts.
3. **Mode Collapse & Linear-Baseline Vulnerability:** Generic autoencoders and foundation model adapters frequently collapse cell-to-cell responder heterogeneity (missing bimodal CRISPRi knockdown penetrance or subpopulation bifurcation) and fail to outperform simple additive/linear prior baselines on out-of-distribution (OOD) perturbations because they lack an explicit control-identity anchor.

`PerturbCFM` resolves all three bottlenecks through a unified, modular OOP architecture.

---

## 2. Mathematical Formulation & Model Architecture

### 2.1 Problem Setup & Notation

For cellular context $c \in \mathcal{C}$ (cell line, donor, or experimental batch) and genetic perturbation $p \in \mathcal{P}$, each CRISPR condition is represented as a target gene set with modality metadata:

$$
p = \{(u_1, m_1), \dots, (u_k, m_k)\}, \quad u_j \in \mathcal{V}, \quad m_j \in \{\text{CRISPRi}, \text{CRISPRa}, \text{CRISPRko}\}
$$

where $p = \varnothing$ denotes non-targeting control guides (`ctrl`), $k = 1$ denotes single-gene perturbations, and $k \ge 2$ denotes combinatorial genetic perturbations.

For each cell over $G$ highly variable genes (HVGs), we observe:
- Raw UMI count vector $\mathbf{x}^{\text{raw}} \in \mathbb{N}_0^G$,
- Total UMI library size $\ell = \sum_{g=1}^G x_g^{\text{raw}}$, and
- Depth-normalized log1p expression $\tilde{\mathbf{x}} = \log\!\left(1 + 10^4 \cdot \frac{\mathbf{x}^{\text{raw}}}{\ell}\right) \in \mathbb{R}_{\ge 0}^G$.

Our objective is to learn a conditional pushforward operator $\mathcal{T}_\theta(\cdot \mid p, c)$ such that:

$$
\mathcal{T}_\theta(\cdot \mid p, c)_{\#} \mathbb{P}_{0,c} \approx \mathbb{P}_{p,c}
$$

capable of zero-shot generalization to **unseen single-gene knockouts/activations** ($u \notin \mathcal{V}_{\text{train}}$) and **unseen combinatorial epistatic interactions** ($p = \{u_1, u_2\} \notin \mathcal{P}_{\text{train}}$).

---

### 2.2 System Architecture Diagram

```text
  Unperturbed Control Cells (x_0, l_0, c)          Leak-Free Multiplex Gene Graph G = (V, E, W)
                   │                                  (GO + STRING + Training-Ctrl Co-Expr)
                   ▼                                                    │
     [Module A: NBManifoldVAE Encoder]                    [Module B: EpistaticGATv2Encoder]
       q_φ(z_0 | x̃_0, c) -> z_0 ∈ R^d                     GATv2 + Multi-Head Epistatic Set Attn
                   │                                                    │
                   │       Context-Stratified Kantorovich OT π*         │ Perturbation Token e_p
                   ├──────────────────────────┬─────────────────────────┤
                   ▼                          ▼                         ▼
            Initial Manifold         [Module C: AdaLNZeroVectorField (OT-CFM)]
             z(t=0) = z_0               dz_t / dt = v_θ(z_t, t | e_p, c)  (t: 0 → 1)
                                                      │
                                                      ▼  Neural ODE + Causal CFG
                                               Predicted Latent ẑ_1
                                                      │
                                                      ▼
                                      [Module A: NBManifoldVAE Decoder]
                                    x̂_1 ~ NB(l_0 · ρ_ψ(ẑ_1, c), θ_g)
```

---

### 2.3 Module A: Count-Aware Negative Binomial Manifold Autoencoder (`NBManifoldVAE`)

Operating continuous flow matching directly on discrete, zero-inflated UMI counts violates statistical count geometry. An encoder $q_\phi(\mathbf{z} \mid \tilde{\mathbf{x}}, \mathbf{c}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\tilde{\mathbf{x}}, \mathbf{c}), \operatorname{diag}(\boldsymbol{\sigma}_\phi^2(\tilde{\mathbf{x}}, \mathbf{c})))$ embeds cells onto a smooth $d$-dimensional transcriptional manifold $\mathcal{Z} = \mathbb{R}^d$.

A generative count decoder $p_\psi(\mathbf{x}^{\text{raw}} \mid \mathbf{z}, \ell, \mathbf{c})$ predicts library-normalized compositional frequencies $\boldsymbol{\rho}_\psi(\mathbf{z}, \mathbf{c}) \in \Delta^{G-1}$ (via softmax) paired with gene-specific inverse dispersion parameters $\boldsymbol{\theta} \in \mathbb{R}_{>0}^G$:

$$
\log p_\psi(\mathbf{x}^{\text{raw}} \mid \mathbf{z}, \ell, \mathbf{c}) = \sum_{g=1}^{G} \left[ \log \frac{\Gamma(x_g^{\text{raw}} + \theta_g)}{\Gamma(\theta_g)\,\Gamma(x_g^{\text{raw}} + 1)} + \theta_g \log \frac{\theta_g}{\theta_g + \ell \rho_g} + x_g^{\text{raw}} \log \frac{\ell \rho_g}{\theta_g + \ell \rho_g} \right]
$$

The autoencoder objective combines the Negative Binomial Evidence Lower Bound (ELBO) with a smooth log1p reconstruction consistency head for deterministic expected-expression readout:

$$
\mathcal{L}_{\text{VAE}}(\phi, \psi) = -\mathbb{E}_{q_\phi(\mathbf{z} \mid \tilde{\mathbf{x}}, \mathbf{c})}\!\left[\log p_\psi(\mathbf{x}^{\text{raw}} \mid \mathbf{z}, \ell, \mathbf{c})\right] + \beta_{\text{KL}}\,\operatorname{KL}\!\left(q_\phi(\mathbf{z} \mid \tilde{\mathbf{x}}, \mathbf{c}) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\right)
$$

---

### 2.4 Module B: Mechanistic Perturbation Encoder (`EpistaticGATv2Encoder`)

To predict transcriptional effects for genes never perturbed during training and capture non-additive multi-gene epistasis (synergy, buffering, suppression, neomorphism):

1. **Leak-Free Multiplex Gene Graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{W})$:**  
   Nodes $\mathcal{V}$ represent genes initialized with spectral/pathway features and learnable embeddings. Directed/undirected weighted edges $\mathbf{W}$ fuse curated **Gene Ontology (GO)** biological-process Jaccard similarity, **STRING** protein-protein interactions, and **training-control-only co-expression** (strictly estimated from unperturbed training control cells to eliminate test-set leakage).
2. **Edge-Weighted `GATv2` Message Passing:**  
   $L$ layers of dynamic multi-head graph attention (`GATv2Conv`) propagate regulatory topology across $\mathcal{G}$ to produce structure-informed node embeddings $\mathbf{H} \in \mathbb{R}^{|\mathcal{V}| \times d_p}$:

$$
\mathbf{h}_u^{(l+1)} = \operatorname{LayerNorm}\!\left(\mathbf{h}_u^{(l)} + \Big\|_{h=1}^{H} \sum_{v \in \mathcal{N}(u)} \alpha_{uv}^{(l,h)} \mathbf{W}_V^{(l,h)} \mathbf{h}_v^{(l)}\right)
$$

3. **Non-Additive Epistatic Set Transformer:**  
   For perturbation $p = \{(u_1, m_1), \dots, (u_k, m_k)\}$, each perturbed target token combines its graph-propagated representation $\mathbf{h}_{u_j}$ with a CRISPR modality embedding $\boldsymbol{\psi}_{\text{mod}}(m_j)$ (distinguishing knockdown/knockout loss-of-function from CRISPRa gain-of-function) and target-gene basal expression context. Multi-Head Self-Attention (`MHSA`) followed by gated pairwise interaction pooling models epistatic cross-talk:

$$
\mathbf{e}_p = \operatorname{Pool}_{\text{attn}}\!\Big(\operatorname{MHSA}\big(\{\mathbf{h}_{u_j} + \boldsymbol{\psi}_{\text{mod}}(m_j)\}_{j=1}^k\big)\Big) + \phi_{\text{pair}}\!\left(\sum_{j < r} \mathbf{h}_{u_j} \odot \mathbf{h}_{u_r}\right) \in \mathbb{R}^{d_p}
$$

For non-targeting controls ($p = \varnothing$), $\mathbf{e}_\varnothing = \mathbf{0}$.

---

### 2.5 Module C: Minibatch Optimal Transport Conditional Flow Matching (`OT-CFM`)

1. **Context-Stratified Kantorovich OT Coupling:**  
   Independent pairing $(\mathbf{z}_0, \mathbf{z}_1) \sim q_0 \otimes q_p$ across unpaired populations produces crossing trajectories, high gradient variance, and biologically implausible cell-cycle jumps. Within each context-matched minibatch of $B$ control cells $\{\mathbf{z}_0^{(i)}\}_{i=1}^B$ and $B$ perturbed cells $\{\mathbf{z}_1^{(j)}\}_{j=1}^B$, we solve the discrete Optimal Transport plan minimizing squared Euclidean action (Waddington minimal-effort principle):

$$
\boldsymbol{\pi}^\star = \arg\min_{\boldsymbol{\pi} \in U(\mathbf{a}, \mathbf{b})} \sum_{i=1}^{B} \sum_{j=1}^{B} \pi_{ij} \|\mathbf{z}_0^{(i)} - \mathbf{z}_1^{(j)}\|_2^2 - \varepsilon H(\boldsymbol{\pi}), \quad U(\mathbf{a}, \mathbf{b}) = \left\{\boldsymbol{\pi} \ge 0 : \boldsymbol{\pi}\mathbf{1} = \tfrac{1}{B}\mathbf{1},\; \boldsymbol{\pi}^\top\mathbf{1} = \tfrac{1}{B}\mathbf{1}\right\}
$$

   supporting both exact Earth Mover's Distance ($\varepsilon = 0$) and entropic Sinkhorn-Knopp ($\varepsilon > 0$).

2. **Straightened Conditional Probability Paths:**  
   Sampling coupled pairs $(\mathbf{z}_0, \mathbf{z}_1) \sim \boldsymbol{\pi}^\star$, flow time $t \sim \mathcal{U}[0, 1]$, and $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, we construct $\mathbf{z}_t = (1 - t)\mathbf{z}_0 + t\mathbf{z}_1 + \sigma_{\min}\boldsymbol{\epsilon}$ and minimize the OT-CFM velocity regression objective:

$$
\mathcal{L}_{\text{OT-CFM}}(\theta, \eta) = \mathbb{E}_{t,\, (\mathbf{z}_0, \mathbf{z}_1) \sim \boldsymbol{\pi}^\star,\, \boldsymbol{\epsilon}} \left[ \left\| v_\theta(\mathbf{z}_t, t \mid \mathbf{e}_p, \mathbf{c}) - (\mathbf{z}_1 - \mathbf{z}_0) \right\|_2^2 \right]
$$

3. **`adaLN-Zero` Control-Identity Anchor:**  
   $v_\theta$ is parameterized as a stack of **Adaptive LayerNorm-Zero (`adaLN-Zero`)** residual blocks modulated by $[\operatorname{Sinusoidal}(t), \mathbf{e}_p, \mathbf{c}]$. Because the final residual gates $\boldsymbol{\alpha}(\mathbf{e}_p, t)$ and output projection are initialized to zero, $v_\theta(\mathbf{z}_t, t \mid \mathbf{e}_p, \mathbf{c}) \equiv \mathbf{0}$ at initialization. Consequently, the initial ODE solution is the **exact unperturbed control identity** $\hat{\mathbf{z}}_1 = \mathbf{z}_0$, forcing gradient updates to learn strictly causal residual trajectories rather than re-learning baseline housekeeping expression.

4. **Causal Classifier-Free Guidance (CFG) at Inference:**  
   During training, $\mathbf{e}_p$ is randomly replaced with the null/non-targeting token $\mathbf{e}_\varnothing$ with probability $p_{\text{drop}}$. At test time, integrating $\frac{d\mathbf{z}_t}{dt} = v_{\text{CFG}}$ from $t=0 \to 1$ isolates the pure genetic intervention effect from background guide/culture drift:

$$
v_{\text{CFG}}(\mathbf{z}_t, t \mid \mathbf{e}_p, \mathbf{c}) = v_\theta(\mathbf{z}_t, t \mid \mathbf{e}_\varnothing, \mathbf{c}) + w_{\text{cfg}} \Big( v_\theta(\mathbf{z}_t, t \mid \mathbf{e}_p, \mathbf{c}) - v_\theta(\mathbf{z}_t, t \mid \mathbf{e}_\varnothing, \mathbf{c}) \Big)
$$

5. **Total Training Objective (with Noise-Scaled Pseudobulk Moment Alignment):**  
   In Phase 1, `NBManifoldVAE` is warmed up via $\mathcal{L}_{\text{VAE}}$. In Phase 2, the flow and GNN encoder optimize:

$$
\mathcal{L}_{\text{total}}(\theta, \eta) = \mathcal{L}_{\text{OT-CFM}}(\theta, \eta) + \lambda_{\text{NS-PB}} \, \mathcal{L}_{\text{NS-PB}}(\theta, \eta)
$$

   where $\mathcal{L}_{\text{NS-PB}}$ aligns decoded minibatch pseudobulk shifts weighted by inverse empirical-Bayes noise variance (defined in Section 3.1).

---

## 3. Domain-Specific Evaluation & Benchmarking Protocol

Global Pearson $R^2$ over all genes is excluded as a primary headline metric because ~90% of genes remain invariant under targeted CRISPR perturbations. Instead, `metrics.py` implements three rigorous, shortcut-resistant tiers alongside mandatory reference baselines.

### 3.1 Tier 1: Pseudobulk Fold-Change Noise Scaling
Let $\boldsymbol{\Delta}_p = \boldsymbol{\mu}_p - \boldsymbol{\mu}_0$ and $\hat{\boldsymbol{\Delta}}_p = \hat{\boldsymbol{\mu}}_p - \boldsymbol{\mu}_0$ denote observed and predicted pseudobulk expression shifts across $G$ genes. Because low guide cell recovery ($N_p$) and low transcript abundance inflate Poisson-Gamma variance, we compute the moderated standard error of $\Delta_{p,g}$:

$$
\hat{\sigma}_{p,g} = \sqrt{\frac{s_{p,g}^2}{N_p} + \frac{s_{0,g}^2}{N_0} + \tau_0^2}
$$

where $s_{p,g}^2, s_{0,g}^2$ are within-condition sample variances and $\tau_0^2 > 0$ is an Empirical-Bayes variance floor (Smyth/`DESeq2` moderation). We report:
- **Noise-Scaled Fold-Change RMSE (`NS-RMSE`):**

$$
\operatorname{NS-RMSE}(p) = \sqrt{ \frac{1}{G} \sum_{g=1}^{G} \left(\frac{\hat{\Delta}_{p,g} - \Delta_{p,g}}{\hat{\sigma}_{p,g}}\right)^2 }
$$

- **SNR-Weighted LFC Pearson $r$** across all HVGs and Top-20 / Top-50 DEGs.

### 3.2 Tier 2: PIE-Style Population Benchmarking (`cell-eval` Paradigm)
Following the *Perturbation is Everything (PIE)* and `cell-eval` framework:
- **DEG Discovery `AUPRC` & Top-$K$ `Jaccard` Overlap:** Precision-recall area and set intersection between predicted moderated effect magnitudes $|\hat{\Delta}_{p,g} / \hat{\sigma}_{p,g}|$ and ground-truth Benjamini-Hochberg FDR-significant DEGs ($q_{p,g} < 0.05$).
- **Directional Sign Concordance & LFC Spearman $\rho$:** Fraction of true DEGs with matching upregulation/downregulation sign and rank-order correlation of effect sizes.
- **Perturbation Discrimination Score (`PDS`):** Evaluates whether predicted perturbation delta $\hat{\boldsymbol{\Delta}}_p$ ranks closer in $L_1$ distance to its true biological target $\boldsymbol{\Delta}_p$ than to all competing held-out perturbations $p' \in \mathcal{P}_{\text{eval}} \setminus \{p\}$:

$$
\operatorname{PDS}(p) = 1 - \frac{1}{|\mathcal{P}_{\text{eval}}| - 1} \sum_{p' \neq p} \mathbb{I}\!\Big[ \|\hat{\boldsymbol{\Delta}}_p - \boldsymbol{\Delta}_{p'}\|_1 \le \|\hat{\boldsymbol{\Delta}}_p - \boldsymbol{\Delta}_p\|_1 \Big]
$$

  (`PDS = 0.5` diagnoses mode collapse onto an average perturbation state; `PDS -> 1.0` confirms perturbation-specific causal resolution).

### 3.3 Tier 3: Single-Cell Distributional Transport & Heterogeneity
To verify preservation of responder variance, bimodal CRISPRi knockdown penetrance, and covariance geometry:
- **Unbiased Entropic 2-Wasserstein Sinkhorn Divergence ($S_\varepsilon$)** in latent/PCA space (exact debiasing guarantees $S_\varepsilon(\mathbb{P}, \mathbb{P}) = 0$):

$$
S_\varepsilon(\hat{\mathbb{P}}_p, \mathbb{P}_p) = \operatorname{OT}_\varepsilon(\hat{\mathbb{P}}_p, \mathbb{P}_p) - \frac{1}{2}\operatorname{OT}_\varepsilon(\hat{\mathbb{P}}_p, \hat{\mathbb{P}}_p) - \frac{1}{2}\operatorname{OT}_\varepsilon(\mathbb{P}_p, \mathbb{P}_p)
$$

- **Gene-wise Exact $W_1$ & $W_2$ Wasserstein Distance** averaged over top DEGs.
- **Fano-Factor Dispersion Error:** Mean absolute log-ratio error of gene-wise Fano factors $F_g = \sigma_g^2 / (\mu_g + \epsilon)$ to capture post-perturbation transcriptional noise shifts.

### 3.4 OOD Generalization Splits & Mandatory Baselines
- **OOD Split Regimes (`PerturbSplitManager`):**
  1. `unseen_single`: Single-gene perturbations held out completely from training (`Replogle` / `Adamson` regime).
  2. `combo_seen2`: Combinatorial pair $\{u_1, u_2\}$ unseen, both singletons $\{u_1\}$ and $\{u_2\}$ seen during training (`Norman` pure epistasis test).
  3. `combo_seen1`: Combinatorial pair $\{u_1, u_2\}$ unseen, exactly one singleton seen.
  4. `combo_seen0`: Combinatorial pair $\{u_1, u_2\}$ unseen, neither singleton seen.
- **Mandatory Baselines (`perturb_cfm/baselines.py`):**
  1. `ControlMeanBaseline`: Predicts unperturbed control distribution ($\hat{\boldsymbol{\Delta}}_p = \mathbf{0}$).
  2. `AdditiveGeneBaseline`: Predicts $\hat{\boldsymbol{\Delta}}_{\{u_1, u_2\}} = \boldsymbol{\Delta}_{\{u_1\}} + \boldsymbol{\Delta}_{\{u_2\}}$ when singletons are observed.
  3. `GraphRidgeBaseline`: $L_2$-regularized linear regression mapping prior-graph node features directly to pseudobulk shifts (*Ahlmann-Eltze et al., Nature Methods 2025*).

---

## 4. Repository Directory Structure & OOP Design

```text
Perturbation/
├── PROJECT_PLAN.md                  # Master mathematical & engineering specification (this file)
├── configs/
│   └── config.yaml                  # Declarative hyperparameters, CRISPR OOD split & ODE solver config
├── perturb_cfm/                     # Core installable OOP package
│   ├── __init__.py                  # Public API surface & version metadata
│   ├── dataset.py                   # AnnData (.h5ad) loader, leak-free GO/co-expr graph builder & OOD splitters
│   ├── model.py                     # NBManifoldVAE, EpistaticGATv2Encoder, AdaLNZeroVectorField, MinibatchOTSolver & PerturbCFM
│   ├── baselines.py                 # Benchmark anchors: ControlMeanBaseline, AdditiveGeneBaseline & GraphRidgeBaseline
│   ├── metrics.py                   # PseudobulkNoiseScaler, PIEEvaluator, OptimalTransportMetrics & PerturbationBenchmarkSuite
│   └── utils.py                     # Typed dataclass config validation, deterministic seeding, EMA & CheckpointManager
├── notebooks/                       # Strictly decoupled from core logic (NO training loops or model classes)
│   ├── 01_perturbseq_eda.ipynb      # EDA only: UMI overdispersion, guide recovery N_p & control manifold QC
│   └── 02_trajectory_viz.ipynb      # Visualization only: ODE vector fields, epistatic GI maps & PIE/Sinkhorn plots
├── tests/
│   └── test_core.py                 # Pytest invariants: adaLN-Zero identity init (v_θ=0), S_ε(P,P)=0 & smoke pipeline
├── train.py                         # OOP PerturbCFMTrainer + CLI (`python train.py --config configs/config.yaml`)
├── evaluate.py                      # Standalone OOD & combinatorial epistasis benchmark CLI
├── pyproject.toml                   # PEP 621 editable package definition (`pip install -e .`)
├── requirements.txt                 # Version-pinned cross-platform PyPI dependencies (pip / uv ready)
├── environment.yml                  # Reproducible Conda/Mamba environment (Python 3.13)
└── README.md                        # PI-ready mathematical, architectural & execution documentation
```

### OOP Module & Class Responsibility Matrix

| File | Classes | Responsibility |
| :--- | :--- | :--- |
| `perturb_cfm/utils.py` | `DataConfig`, `ModelConfig`, `TrainConfig`, `ExperimentConfig`, `EMA`, `CheckpointManager` | Strongly typed YAML-to-dataclass configuration validation, deterministic RNG seeding (`torch`, `numpy`, `cudnn`), shadow EMA parameters for stable ODE trajectory integration, and atomic checkpoint serialization. |
| `perturb_cfm/dataset.py` | `GenePriorGraphBuilder`, `PerturbSplitManager`, `PerturbSeqDataset`, `ContextStratifiedSampler`, `PerturbSeqDataModule` | Loads `.h5ad` Perturb-seq matrices (`X` / `layers["counts"]`), parses CRISPR guide labels (`"CEBPB+KLF1"`, `"ctrl"`), builds leak-free multiplex gene graphs, creates Norman/Replogle OOD splits, yields context-stratified `(ctrl, pert)` minibatches, and provides a realistic synthetic Perturb-seq `.h5ad` generator for zero-download smoke runs. |
| `perturb_cfm/model.py` | `NBManifoldVAE`, `EpistaticGATv2Encoder`, `AdaLNZeroBlock`, `AdaLNZeroVectorField`, `MinibatchOTSolver`, `PerturbCFM` | Clean `nn.Module` composition implementing the Negative Binomial latent encoder/decoder, edge-weighted `GATv2` + epistatic set self-attention, Kantorovich/Sinkhorn minibatch OT coupling, zero-initialized residual velocity network, and `torchdiffeq` ODE integration with Causal CFG. |
| `perturb_cfm/baselines.py` | `BasePerturbationBaseline`, `ControlMeanBaseline`, `AdditiveGeneBaseline`, `GraphRidgeBaseline` | Standardized `.fit()` / `.predict()` OOP hierarchy for rigorous head-to-head comparison against linear and additive reference models. |
| `perturb_cfm/metrics.py` | `PseudobulkNoiseScaler`, `PIEEvaluator`, `OptimalTransportMetrics`, `PerturbationBenchmarkSuite` | Modular statistical evaluators returning per-perturbation DataFrames and subgroup-aggregated (`unseen_single`, `combo_seen0/1/2`) summary dictionaries. |
| `train.py` | `PerturbCFMTrainer` | Encapsulates two-stage optimization, gradient clipping, cosine learning-rate scheduling, EMA evaluation, baseline comparison, and rich terminal reporting via a single CLI entrypoint. |

---

## 5. Dependency Specification & Reproducibility Guarantees

### Cross-Platform Engineering Safeguards
1. **Runtime Pin (`Python 3.13`):** `scanpy==1.13.0` requires Python >=3.13 and `PyYAML==6.0.2` does not build on 3.14, so 3.13 is the only interpreter that satisfies every pin. Matches modern `scverse` (`squidpy==1.8.4`, `scanpy==1.13.0`, `anndata==0.13.4`) with pre-built binary wheels for `torch`, `POT`, and `numba` across Linux (`x86_64` CUDA/CPU), macOS (`arm64` MPS), and Windows (`amd64`).
2. **Pure-PyTorch Scatter in PyG (`torch-geometric==2.8.1`):** Executes `GATv2Conv` via native PyTorch `scatter_reduce` / `index_add`, eliminating fragile C++/CUDA source compilation failures from legacy `torch-scatter`/`torch-sparse` extensions.
3. **Numba ABI Compatibility (`numpy>=2.1.0,<2.5.0`):** Bounds NumPy 2.x within `numba`/`llvmlite`'s supported ABI window so `scanpy` and `squidpy` install and import cleanly in a single command.

### `requirements.txt`
```txt
# =============================================================================
# PerturbCFM: Graph-Conditioned Optimal Transport Flow Matching
# Target Runtime: Python 3.13 (scanpy==1.13.0 needs >=3.13; PyYAML==6.0.2 does not build on 3.14)
# One-click install:
#   uv venv --python 3.13 && uv pip install -r requirements.txt
#   OR: pip install -r requirements.txt
# =============================================================================

# --- Deep Learning, Geometric GNN & Continuous-Time ODE Core ---
torch>=2.6.0,<2.16.0
torch-geometric==2.8.1
torchdiffeq==0.2.5
POT==0.9.7

# --- Single-Cell Transcriptomics & Prior Graph Ecosystem (scverse) ---
anndata==0.13.4
scanpy==1.13.0
squidpy==1.8.4
h5py>=3.12.1,<3.15.0

# --- Scientific Computing & Statistical Benchmarking ---
numpy>=2.1.0,<2.5.0
scipy>=1.14.1,<1.19.0
scikit-learn>=1.6.0,<1.10.0
pandas>=2.2.3,<2.4.0
networkx==3.4.2

# --- Configuration, Structured CLI Logging & Visualization ---
PyYAML==6.0.2
tqdm==4.67.1
rich==13.9.4
matplotlib>=3.9.2,<3.11.0
seaborn==0.13.2

# --- Exploratory Analysis Notebooks & Automated Testing ---
jupyterlab>=4.3.0,<5.0.0
ipykernel>=6.29.5,<7.0.0
pytest==8.3.4
```

### `environment.yml`
```yaml
name: perturb-cfm
channels:
  - conda-forge
dependencies:
  - python=3.13
  - pip>=24.2
  - pip:
      - -r requirements.txt
```

---

## 6. Staged Implementation Roadmap

- [x] **STEP 1:** Mathematical formulation & three-pillar architectural design (`NBManifoldVAE` + `EpistaticGATv2Encoder` + `OT-CFM` with `adaLN-Zero` & Causal CFG) + Noise-Scaled/PIE/Sinkhorn evaluation specification.
- [x] **STEP 2:** Modular OOP directory architecture, `requirements.txt`, `environment.yml`, and master specification (`PROJECT_PLAN.md`).
- [ ] **STEP 3:** Sequential implementation of core Python modules:
  - **3a:** Package scaffolding (`pyproject.toml`, `perturb_cfm/__init__.py`, `perturb_cfm/utils.py`, `configs/config.yaml`)
  - **3b:** Data & leak-free prior graph pipeline (`perturb_cfm/dataset.py`)
  - **3c:** Core neural & optimal transport architecture (`perturb_cfm/model.py`)
  - **3d:** Statistical evaluation suite & linear/additive baselines (`perturb_cfm/metrics.py`, `perturb_cfm/baselines.py`)
  - **3e:** Training & evaluation CLIs + unit tests + visualization/EDA notebooks (`train.py`, `evaluate.py`, `tests/test_core.py`, `notebooks/`)
- [ ] **STEP 4:** PI-ready `README.md` with biological framing, equations, installation, and one-liner reproduction commands.
