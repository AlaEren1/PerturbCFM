# PerturbCFM

**Predicting single-cell transcriptional responses to genetic perturbations with prior-graph-conditioned, minibatch optimal-transport flow matching on a count-aware latent space.**

> **Status: research code, version 0.1.0. One full-size model has been trained on real data (Norman et al. 2019, one split, one training run, one T4 GPU). The result is mixed: it is competitive with the best simple baselines but does not clearly beat them.**
> The pipeline (data → training → evaluation) runs end to end and is covered by 77 automated tests. On the real Norman test split the model is on par with the sum-of-singletons
> (Additive) baseline on overall discrimination (PDS 0.818 vs 0.817), has a modest edge over GraphRidge on weighted LFC correlation and on top-gene Wasserstein distance, **does not** beat Additive on
> combinations of two seen genes (`combo_seen2`) and **does not** beat the TrainMean baseline on DEG AUPRC for unseen genes (see
> [Results](#6-results-so-far-and-what-they-do-and-do-not-mean)). It is one split and one seed: the intervals are wide and nothing here supports a claim about causal biology or about clinical use.

**Author:** Ali Eren Onay, Kocaeli University, Faculty of Medicine · **Repository:** <https://github.com/AlaEren1/PerturbCFM> · **License:** MIT (see [LICENSE](LICENSE))

---

## Contents

1. [Motivation](#1-motivation)
2. [Method](#2-method)
3. [Evaluation protocol](#3-evaluation-protocol)
4. [Installation](#4-installation)
5. [Running it](#5-running-it)
6. [Results so far and what they do and do not mean](#6-results-so-far-and-what-they-do-and-do-not-mean)
7. [Using your own data](#7-using-your-own-data)
8. [Reproducibility and testing](#8-reproducibility-and-testing)
9. [Limitations and untested paths](#9-limitations-and-untested-paths)
10. [Repository layout](#10-repository-layout)
11. [References](#11-references)
12. [Authors and licence](#12-authors-and-licence)

---

## 1. Motivation

**Virtual-cell modelling** asks for a model that, given a cell state and an intervention, predicts the resulting cell state. Pooled CRISPR
screens read out in single cells (Perturb-seq) are the main source of training data for this: Norman et al. measured combinatorial
CRISPRa perturbations in K562 cells, and Replogle et al. performed genome-scale CRISPRi screens. Three facts make the learning problem hard.

* **The observations are unpaired.** Sequencing destroys the cell. For one cell we see either its unperturbed state or its perturbed
  state, never both, so there are no counterfactual pairs `(x_control, x_perturbed)`, only two *populations* per context: non-targeting
  controls and the cells carrying perturbation `p`.
* **The combinatorial space is too large to measure.** `N` genes give `N(N-1)/2` pairs. A useful model must generalise to **unseen
  genes** and **unseen combinations** of seen genes.
* **Counts are noisy and the bar is low.** UMI counts are sparse and overdispersed, per-perturbation cell numbers are small, and a recent
  benchmark found that deep models did not outperform deliberately simple linear and additive baselines (Ahlmann-Eltze et al., 2025). Any
  new method has to be judged against those baselines, with noise taken into account.

**What PerturbCFM does about this.** It learns a conditional transport map from the control distribution to the perturbed distribution of
each context. During training, *minibatch optimal transport* **constructs** a pairing between control and perturbed cells under a
minimal-transport-cost assumption, which turns the two unpaired populations into a regression problem for a velocity field. This works around
the missing pairs; it does not recover the true counterfactual pairing, and it makes no causal claim. The perturbation enters through an embedding computed from a
prior gene graph (GO, STRING, training-control co-expression), which is what allows a prediction for a gene that was never perturbed in training.

**What this repository does not claim.** It does not claim causal identification (the "guidance" mechanism is a regularised conditional
generator), dose-response modelling (dose is not identifiable in Norman- or Replogle-style data), or that a model trained on one cell line transfers to another.

---

## 2. Method

Notation. Context `c` (cell line / batch), perturbation `p = {(u_1, m_1), …, (u_k, m_k)}` with target genes `u_j` and CRISPR modality `m_j`,
`p = ∅` for non-targeting controls, `G` highly variable genes, raw UMI counts `x ∈ ℕ₀^G`, library size `ℓ = Σ_g x_g` **over the same `G` genes the
decoder models** (this differs from papers that normalise over the full transcriptome).

```
 control cells (x0, c)                         prior gene graph  (GO + STRING + train-control co-expression)
        │                                                  │
 [A] NB-VAE encoder  q(z0 | x0, c)               [B] GATv2 node states -> set encoder -> e_p
        │                                                  │
        └────────── per-(context, perturbation) minibatch OT coupling ──────────┐
                                                                                ▼
                              [C] adaLN-Zero vector field   dz/dt = v(z_t, t | e_p, c),   t: 0 -> 1
                                                                                │
                                              ODE solve (dopri5) with classifier-free guidance
                                                                                ▼
                       [A] NB decoder   x ~ NB( ℓ0 · ρ(z1, c), θ )     (ℓ0 = the control cell's own library size)
```

### Module A. Negative-binomial manifold VAE (`NBManifoldVAE`)

A VAE embeds cells in a smooth latent space `z ∈ ℝ^d`; the decoder predicts gene frequencies `ρ = softmax(f(z, c))` and per-gene inverse dispersions `θ_g`:

$$
\log p(x \mid z, \ell, c) = \sum_{g=1}^{G}\Big[\log\tfrac{\Gamma(x_g+\theta_g)}{\Gamma(\theta_g)\Gamma(x_g+1)} + \theta_g \log\tfrac{\theta_g}{\theta_g+\ell\rho_g} + x_g \log\tfrac{\ell\rho_g}{\theta_g+\ell\rho_g}\Big],
\qquad
\mathcal{L}_{\text{VAE}} = -\mathbb{E}_{q}\big[\log p\big] + \beta\,\mathrm{KL}\big(q(z\mid x,c)\,\|\,\mathcal{N}(0,I)\big).
$$

Raw counts are **required** (log-normalised input is refused by a gate). The default is `β = 0.01`, because `β = 1` made the latent collapse to zero
active dimensions on the synthetic data; the trainer monitors the number of active latent dimensions and refuses to train the flow on a dead latent.

### Module B. Epistatic perturbation encoder (`EpistaticGATv2Encoder`)

1. **Prior graph.** Nodes are genes; edges fuse GO biological-process similarity, STRING interactions and co-expression **estimated from training control cells only**.
   Node inputs are spectral and pathway features plus a learnable per-gene embedding.
2. **Message passing.** `L` edge-aware GATv2 layers with residual connections and LayerNorm produce structure-informed gene states `h_u`.
3. **Set encoder.** For `p = {(u_j, m_j)}` each target becomes a token `h_{u_j} + ψ_mod(m_j)` (+ basal expression of the target), scaled by a
   learnable Hill-type gate `a_j ∈ (0,1)` (a per-modality efficacy curve, *not* a measured dose-response). Multi-head self-attention mixes the tokens.
4. **Non-additive pooling.** A sigmoid-gated *sum* over tokens passes through a learnable per-channel signed Hill saturation
   `V · sign(x)|x|^n / (K^n + |x|^n)`, with `n ≥ 1`. A pairwise term `φ(Σ_{j<r} a_j h_j ⊙ a_r h_r)` is exactly zero for single-gene perturbations.
   Controls get `e_∅ = 0`.

### Module C. Minibatch OT conditional flow matching (`AdaLNZeroVectorField`, `MinibatchOTSolver`)

* **Coupling.** Each training group is one `(context, perturbation)` with `B` control and `B` perturbed cells. An exact (`ot.emd`) or entropic
  (Sinkhorn) plan is solved **separately per group**, so control cells are never paired across contexts or perturbations.
* **Objective.** With paired `(z_0, z_1)`, `t ~ U[0,1]` and `z_t = (1-t) z_0 + t z_1 + σ_min ε`:

$$
\mathcal{L}_{\text{CFM}} = \mathbb{E}\,\big\| v_\theta(z_t, t \mid e_p, c) - (z_1 - z_0) \big\|^2 .
$$

* **adaLN-Zero.** `v_θ` is a stack of adaptive-LayerNorm residual blocks modulated by `[t, e_p, c]`, with every block gate and the output layer
  zero-initialised, so `v_θ ≡ 0` at initialisation and the ODE returns `z_0` exactly (identity **in latent space**; the decoded prediction at
  initialisation is a reconstruction of the control cell, not the control cell itself).
* **Classifier-free guidance.** During training `e_p` is replaced by `e_∅` with probability `p_drop`; at inference
  `v = v(∅) + w (v(e_p) − v(∅))`. Because the null token is trained against *perturbed* targets, `v(∅)` is the context's **average-perturbation field**,
  not "no perturbation": this is standard guidance, not causal isolation.
* **Noise-scaled pseudobulk loss (NS-PB).** An auxiliary term aligns decoded group pseudobulks with observed ones, weighted by the inverse moderated variance.

Two training phases: (1) VAE warm-up with KL annealing, (2) VAE frozen, encoder + vector field trained with an EMA; the EMA model is the one validated and evaluated.

---

## 3. Evaluation protocol

**Out-of-distribution splits** (`PerturbSplitManager`). Held-out *genes* (not just held-out cells) are drawn first; combinations containing a held-out gene
leave the training set. Test perturbations are then labelled `unseen_single`, or `combo_seen{0,1,2}` according to how many of the combination's genes have
their singleton in training. HVGs, basal expression and the co-expression graph are computed from training cells only (a leak test in `dev_checks/` shows that
scrambling every held-out *perturbed* cell changes none of them; it does not scramble held-out controls).

**Reference models** (`baselines.py`), all fitted on training data only: `ControlMean` (no change), `TrainMean` (average training shift: the bar for unseen
perturbations; **an addition to the original design**), `Additive` (sum of training singletons), `GraphRidge` (ridge regression from summed target-gene graph features;
one member of the linear-baseline family, not the exact model of Ahlmann-Eltze et al.). The benchmark also reports `PerturbCFM[no flow]` (same decoder, flow switched off) and a
split-half **noise ceiling**.

**Metrics** (`metrics.py`), in log-normalised expression against same-split controls:

| tier | metrics |
|---|---|
| 1. pseudobulk shift | noise-scaled RMSE and skill (`1 - MSE / MSE(no change)`), inverse-variance-weighted LFC Pearson r, top-DEG Pearson r |
| 2. population (PIE-style) | DEG AUPRC and top-K Jaccard (Welch test + Benjamini-Hochberg), sign concordance, LFC Spearman, Perturbation Discrimination Score (PDS) |
| 3. distributional | debiased Sinkhorn divergence in PCA space, gene-wise exact W1 / W2 (POT), Fano-factor error |
| epistasis | `gain_add` = 1 − SSE(prediction) / SSE(additive), non-target genes; `combo_seen2` only |

Choices that keep comparisons honest: the perturbed target genes are **excluded** from gene-wise metrics by default; an oracle that knows the true expected
shift scores a noise-scaled RMSE of about 1, not 0, so every number is shown next to the "no change" value; `PDS = 0.5` is the level of a predictor with no
perturbation-specific information (averaged over a context); summaries and bootstrap intervals use **perturbations** as the unit; the test split is touched only
by `evaluate.py`. **Gain over additive** (`gain_add`) asks the epistasis question directly: is the prediction closer to the observed shift of a combination than the plain sum of its two training singletons?
It is 0 for `Additive` by construction and positive only when a predictor beats additivity. It is defined only where every target has a training singleton (`combo_seen2`) and is reported as "—" elsewhere:
with a missing single, the additive reference is not additivity, so a "gain" there would measure knowledge of an unseen gene, not epistasis. A Pearson correlation between (prediction − additive) and (observed − additive)
was rejected on purpose, because both sides share the −additive term and a "no change" predictor scores well on buffering combinations. Because its mean is capped at 1 but unbounded below (a few near-additive combinations dominate it), it is reported with `beats_add`, the fraction of combinations predicted better than the sum of singles. `gain_add_ceiling` (per-condition CSVs) is the score of an oracle that
knows the true mean shift: an *upper bound*, not a target, because the additive reference is built from noisy singletons that no predictor trained on them can denoise.

**Tier 3 cost and its cap.** Sinkhorn is O(n²) in cells per side, so Tier 3 uses a seeded subsample of at most `tier3_max_cells` (default 200; `evaluate.py --tier3-max-cells`) cells per side, with identical rows for every predictor.
This is separate from `max_cells` (500), which fixes the control cells every predictor sees and therefore the Tier 1-2 numbers. The cap is stored in every result (`info.json`, report header): Sinkhorn / W1 / Fano values carry a
finite-sample bias that depends on it, so compare them only across runs with the same cap. On Norman the full baseline benchmark with Tier 3 on takes about 1.5 minutes (it did not finish in 13 minutes before the fix: a few large-effect
conditions triggered a 30-second log-domain retry that ended at the same error as the fast solver).

**Several splits.** `scripts/run_multisplit_baselines.py` (module `perturb_cfm/multisplit.py`) repeats the baseline benchmark over several `data.split.seed` values and reports mean ± SD of the per-split subgroup means,
the number of perturbations per subgroup in each split and paired per-split differences. The SD is descriptive, not a confidence interval (test sets of different splits overlap). A trained checkpoint is tied to one split
(data fingerprint), so the multi-split protocol for the model means one training run per split (`predictors_factory`).

The "PIE-style" metrics follow the project plan's description; this repository does not use or reproduce the Arc Institute's `cell-eval` package.

---

## 4. Installation

Requires **Python 3.13** (`scanpy==1.13.0` needs ≥ 3.13 and `PyYAML==6.0.2` does not build on 3.14). Tested on Windows 11 with CPU PyTorch; Linux, macOS and
CUDA are **untested**.

```bash
git clone https://github.com/AlaEren1/PerturbCFM.git && cd PerturbCFM
uv venv --python 3.13 .venv
.venv\Scripts\activate                      # Linux / macOS: source .venv/bin/activate
uv pip install -r requirements.txt          # pinned scientific stack (torch, PyG, POT, scanpy, ...)
uv pip install -e . --no-deps               # the perturb_cfm package
pytest tests                                # 77 tests, about 2 minutes on a CPU
```

* The default PyPI `torch` wheel is used (CPU on Windows). For a GPU, install the matching CUDA build of PyTorch first; this path is untested here.
* A conda environment file (`environment.yml`, run `conda env create -f environment.yml` from the repository root) is provided but was **not** tested; the commands above were.

---

## 5. Running it

Run everything from the repository root (paths in the configs are relative).

### Smoke test (synthetic data, CPU, about a minute)

```bash
python train.py    --config configs/smoke.yaml
python evaluate.py --run-dir runs/smoke
```

Measured on a 4-thread Windows CPU: training 48 s, evaluation 20 s. This checks the plumbing; the model is tiny and the data synthetic.
The notebooks then read these outputs: `jupyter lab notebooks/` (see [layout](#10-repository-layout)).

### Pilot on real Norman counts (reduced model, a few minutes, CPU)

```bash
python train.py    --config configs/pilot.yaml                      # needs data/norman2019 and data/priors (scripts/fetch_*.py)
python evaluate.py --run-dir runs/norman2019_pilot --no-tier3       # drop --no-tier3 for the full table
```

`configs/pilot.yaml` has the **same `data:` block as `configs/norman.yaml`** (same panel, same split) and a small model (latent 32, vector field 128 x 3, 600 VAE + 300 flow steps, fixed-step `midpoint` ODE solver).
It is a health check before a GPU run: does the pipeline run on real raw counts, does the latent stay alive, do the losses fall. It is **not** a result and must not be quoted as one.
Measured on the 4-thread CPU: 36 s of data setup, 600 VAE steps at 14 it/s, 300 flow steps at about 2 it/s, three in-training validations of 13 to 15 s each: **4 min 26 s** to train, then about 3 min to evaluate (it rebuilds the data).

### Full-size configuration

```bash
python train.py    --config configs/config.yaml                  # add --resume auto to continue an interrupted run
python evaluate.py --run-dir runs/perturbcfm_synthetic --split test
```

Overrides without editing YAML: `--set train.flow_steps=5000 --set model.vae.beta_kl=0.01` (repeatable). **Runtime:** measured on the same 4-thread CPU, the
default model trains at about 25 steps/s (VAE) and **0.8 steps/s (flow)**, so the default 3,000 + 20,000 steps would take roughly 2 minutes plus **about 7 hours**
(an extrapolation, not a measured full run) before validation overhead. In practice that is a GPU-class job. The full-size `configs/norman.yaml` run was done on a Colab **T4 GPU in fp32** (`amp: none`):
3,000 VAE steps plus 6,000 flow steps (early-stopped; budget 20,000) took about 22 minutes including in-loop validation (log: `results/norman2019_fullsize/train.log`). bf16/fp16 on GPU are still untested.

`evaluate.py` rebuilds the model and data from the **checkpoint's own config**, refuses to run if the data differ from training (fingerprint over genes, contexts and
split assignment; it does not cover the counts matrix), evaluates the EMA weights by default, and writes markdown / CSV / JSON next to the run. It prints, per subgroup
(`unseen_single`, `combo_seen0/1/2`, `all`), mean ± SEM over perturbations for every predictor, plus paired differences with 95% bootstrap intervals.

---

## 6. Results so far and what they do and do not mean

There are two sets of results: the smoke run on **synthetic** data (a plumbing check) and the full-size run on **real Norman data** (further down). The synthetic priors are *derived from the planted truth*, so strong baselines are expected there.
Synthetic smoke run, test split, 14 perturbations (4 `unseen_single`, 1 `combo_seen0`, 6 `combo_seen1`, 3 `combo_seen2`); mean ± SEM over perturbations:

| predictor | NS-skill ↑ | LFC r (weighted) ↑ | PDS ↑ |
|---|---|---|---|
| ControlMean (no change) | 0.000 | 0.000 | 0.500 ± 0.066 |
| TrainMean | −0.039 ± 0.022 | 0.122 ± 0.026 | 0.500 ± 0.067 |
| Additive | −0.350 ± 0.089 | 0.128 ± 0.035 | 0.698 ± 0.064 |
| GraphRidge | 0.013 ± 0.028 | 0.236 ± 0.038 | 0.659 ± 0.068 |
| **PerturbCFM** (400 + 400 steps, tiny model) | −0.214 ± 0.025 | 0.023 ± 0.027 | 0.497 ± 0.071 |
| split-half noise ceiling | n/a | 0.256 ± 0.025 | 0.725 ± 0.052 |

* The smoke-trained model is **worse than the simple baselines**. GraphRidge sits near the noise ceiling because the synthetic priors are optimistic.
* With 14 test perturbations (1 to 6 per subgroup) every interval is wide; absence of a difference is not evidence of equivalence.
* The synthetic generator is negative-binomial by construction, and no GO/STRING prior here comes from real annotation.
* Checkpoint selection on validation PDS is noisy at this scale (7 validation perturbations); `val/flow_loss` is the more stable signal (see `PROGRESS.md`).

### Real data: baselines on Norman et al. (2019)

K562 CRISPRa Perturb-seq (scPerturb release, Zenodo [10.5281/zenodo.7041849](https://doi.org/10.5281/zenodo.7041849)): 111,445 cells, 2,057 genes kept by a minimum-expression HVG filter
(`hvg_min_mean = 0.05` UMI/cell) plus 3 unmeasured targets. Prior graph = GO biological process + STRING v12 (score ≥ 700) + training-control co-expression: 16.7% isolated nodes, and 75% of the
held-out test genes have a GO or STRING edge. One split (seed 42), test = 67 perturbations (16 `unseen_single`, 5 `combo_seen0`, 22 `combo_seen1`, 24 `combo_seen2`). Mean over perturbations;
metrics that do not depend on the noise estimate:

| predictor | Pearson of the shift, all | Pearson, `unseen_single` | Spearman, all | PDS, all |
|---|---|---|---|---|
| ControlMean (no change) | 0.000 | 0.000 | 0.000 | 0.500 |
| TrainMean | 0.519 | 0.458 | 0.445 | 0.500 |
| Additive | 0.525 | 0.000 (no information) | 0.448 | 0.817 |
| GraphRidge | 0.595 | 0.444 | 0.519 | 0.718 |
| GraphRidge + PCA10 | 0.635 | 0.445 | 0.554 | 0.788 |
| split-half noise ceiling | 0.851 | 0.795 | 0.696 | 0.983 |

* **Additive already reaches the ceiling for seen combinations**: on `combo_seen2` Pearson 0.877 against a 0.890 ceiling and PDS 0.98, so there is almost no headroom for total-shift correlation there. A total-shift correlation does not test epistasis.
* **Headroom is on unseen genes**: for the 16 `unseen_single` perturbations every baseline (about 0.45) is far from the ceiling (0.80), and PDS stays near the null (0.73 to 0.76).
* **The priors matter, but not enough for unseen genes.** GraphRidge minus TrainMean is +0.076 with GO + STRING and −0.011 with co-expression alone (same panel); on `unseen_single` it stays at −0.014.
* One split and 16 unseen singles: treat differences of a few hundredths as noise. The variance-weighted metrics (`ns_skill`, `pearson_w`) are reliable on this panel only because of the HVG filter; the evaluator warns when they are not.

**Five random splits (seeds 42 to 46; baselines only, mean ± SD over splits of the per-split subgroup mean).** Test sets hold 65 to 81 perturbations; `unseen_single` is 16 in every split, but `combo_seen0` ranges from 1 to 8
(read it as anecdote). The SD is descriptive, not a confidence interval (test sets overlap); the paired differences below cancel most of the split-to-split variation.

| predictor | Pearson, all | Pearson, `unseen_single` | Pearson, `combo_seen2` | PDS, `unseen_single` | Gain vs Additive, `combo_seen2`: mean | median | fraction of combos beating Additive |
|---|---|---|---|---|---|---|---|
| TrainMean | 0.524 ± 0.023 | 0.430 ± 0.060 | 0.607 ± 0.038 | 0.751 ± 0.034 | −1.500 ± 0.175 | −1.22 | 0.16 |
| Additive | 0.565 ± 0.035 | 0 (no information) | 0.871 ± 0.011 | 0.751 ± 0.027 | 0 (by definition) | 0 | 0 (never beats itself) |
| GraphRidge | 0.586 ± 0.012 | 0.414 ± 0.067 | 0.729 ± 0.022 | 0.777 ± 0.039 | −0.799 ± 0.204 | −0.46 | 0.25 |
| GraphRidge + PCA10 | 0.629 ± 0.013 | 0.419 ± 0.070 | 0.795 ± 0.020 | 0.781 ± 0.036 | −0.346 ± 0.048 | −0.17 | 0.37 |
| split-half noise ceiling | 0.849 ± 0.020 | 0.786 ± 0.035 | 0.874 ± 0.016 | 1.000 | n/a | n/a | n/a |

* **The seed-42 picture holds on every split.** GraphRidge + PCA10 beats TrainMean on Pearson (all) in 5 of 5 splits (+0.105 ± 0.029), but on `unseen_single` it does not (−0.011 ± 0.013, better in 1 of 5): the prior graph does not help a linear model predict the *shift* of an unseen gene. Its only gain there is discrimination: PDS +0.030 ± 0.022 over TrainMean (better in 5 of 5; the PDS null is about 0.75).
* **No baseline beats additivity on average on seen combinations, but the mean overstates it.** `gain_add` on `combo_seen2` has a negative mean for every baseline in every split (best: GraphRidge + PCA10, −0.346 ± 0.048), but it is capped at 1 and unbounded below, so a few combinations where additivity is nearly perfect dominate the mean (per-combination minima −3 to −11). The median is less extreme (PCA10 −0.17, GraphRidge −0.46) and GraphRidge + PCA10 *is* closer to the data than the sum of singles for 37% of combinations (46 of 124, pooled over the five splits, whose test sets overlap, so these are not 124 independent combinations). The median and the fraction beating Additive (`beats_add`) are the numbers to track next to the mean; the median and pooled counts above were computed from the per-condition CSVs, the fraction is now a metric of `evaluate.py`.
* The oracle upper bound on `gain_add` is about 0.73 to 0.79 per split, so there is measurable room beyond the sum of singles (part of it is the noise in the singletons themselves, which a model trained on them can only partly remove). A trained model should be judged on the median and on the fraction of combinations it predicts better than additivity, not on the mean alone.
* The Sinkhorn-based `sinkhorn_skill` (200 cells per side) ranks the predictors like the shift metrics (Additive 0.345 on `combo_seen2`, GraphRidge + PCA10 0.308); read it only against runs with the same cell cap.

### Real data: full-size PerturbCFM on Norman et al. (2019), one split, one training run

`configs/norman.yaml` at the default model size (NB-VAE latent 64, 2,057 genes; parameters: VAE 2.44 M, perturbation encoder 0.47 M, vector field 18.3 M), trained on a Colab T4: 3,000 VAE steps (64 of 64 latent units active), then flow matching with
early stopping on validation. **Selection:** `best.pt` is the checkpoint with the lowest `val/flow_loss` (flow step 1,500); training stopped at flow step 6,000 after 10 evaluations without improvement in `val/pds` or `val/sinkhorn_skill`.
`val/flow_loss` rose from 0.796 to 0.929 after step 1,500, so the model overfits quickly and the best checkpoint is early. Evaluation: test split (same split as the baselines above, seed 42, 67 perturbations), EMA weights, `dopri5`, Tier 3 at 200 cells per side.
Mean ± SEM over perturbations (full tables, paired bootstrap intervals and per-condition values: [`results/norman2019_fullsize/`](results/norman2019_fullsize/eval_test/report.md)):

| group (n) | predictor | LFC r (weighted) ↑ | LFC r top-20 ↑ | DEG AUPRC ↑ | PDS ↑ | Sinkhorn skill ↑ | W1 top ↓ |
|---|---|---|---|---|---|---|---|
| all (67) | TrainMean | 0.489 ± 0.036 | 0.633 ± 0.050 | 0.553 ± 0.019 | 0.500 ± 0.036 | 0.109 ± 0.022 | 0.452 ± 0.022 |
| | Additive | 0.508 ± 0.049 | 0.584 ± 0.057 | 0.536 ± 0.033 | 0.817 ± 0.029 | 0.183 ± 0.025 | 0.393 ± 0.019 |
| | GraphRidge | 0.567 ± 0.038 | 0.709 ± 0.045 | 0.590 ± 0.022 | 0.717 ± 0.035 | 0.159 ± 0.031 | 0.401 ± 0.018 |
| | **PerturbCFM** | **0.612 ± 0.040** | **0.736 ± 0.051** | 0.587 ± 0.023 | **0.818 ± 0.029** | 0.171 ± 0.049 | **0.302 ± 0.017** |
| | split-half noise ceiling | 0.804 ± 0.016 | 0.973 ± 0.014 | 0.708 ± 0.017 | 0.983 ± 0.010 | n/a | n/a |
| `unseen_single` (16) | TrainMean | 0.440 ± 0.077 | 0.510 ± 0.134 | **0.475 ± 0.041** | 0.729 ± 0.064 | 0.050 ± 0.045 | 0.335 ± 0.035 |
| | Additive (= no change) | 0.000 | 0.000 | 0.191 ± 0.027 | 0.724 ± 0.064 | 0.000 | 0.392 ± 0.042 |
| | GraphRidge | 0.421 ± 0.070 | 0.546 ± 0.115 | 0.458 ± 0.040 | 0.762 ± 0.057 | **0.074 ± 0.034** | 0.328 ± 0.034 |
| | **PerturbCFM** | **0.461 ± 0.067** | **0.662 ± 0.093** | 0.442 ± 0.043 | **0.808 ± 0.057** | −0.028 ± 0.087 | **0.292 ± 0.030** |
| `combo_seen2` (24) | Additive | **0.854 ± 0.012** | **0.958 ± 0.007** | **0.767 ± 0.016** | **0.978 ± 0.016** | 0.346 ± 0.036 | 0.366 ± 0.030 |
| | GraphRidge | 0.702 ± 0.037 | 0.843 ± 0.036 | 0.670 ± 0.028 | 0.760 ± 0.059 | 0.253 ± 0.039 | 0.434 ± 0.030 |
| | **PerturbCFM** | 0.775 ± 0.027 | 0.878 ± 0.038 | 0.673 ± 0.025 | 0.852 ± 0.048 | **0.358 ± 0.046** | **0.285 ± 0.028** |

What the numbers do and do not support (paired differences, 95% bootstrap intervals over perturbations, no multiple-comparison correction):

* **Overall discrimination ties with Additive:** PDS 0.818 vs 0.817 (difference +0.002 [−0.055, +0.060]). The model is clearly better than GraphRidge on PDS (+0.101 [+0.047, +0.157]) and on weighted LFC r (+0.045 [+0.008, +0.083]), and better than Additive on weighted LFC r (+0.105 [+0.030, +0.179]) and on top-gene Wasserstein distance (W1 top lower by 0.091 [0.057, 0.126] than Additive). It is **not** better than GraphRidge on DEG AUPRC (−0.003 [−0.021, +0.016]).
* **Unseen genes (`unseen_single`): a modest, uncertain edge.** Weighted LFC r 0.461 against TrainMean 0.440 (+0.021 [−0.036, +0.080]) and GraphRidge 0.421 (+0.040 [−0.023, +0.121]): not distinguishable. The top-20 LFC r is higher (0.662 vs 0.510 and 0.546; +0.153 [+0.018, +0.330] and +0.117 [+0.015, +0.253]), but that is a top-gene metric on 16 perturbations. DEG AUPRC is **below** TrainMean (0.442 vs 0.475, −0.033 [−0.064, 0.000]) and PDS is not significantly above TrainMean or GraphRidge. The Sinkhorn skill is slightly negative here (−0.028), i.e. the generated population is not closer to the truth than "no change" for unseen genes. (The +0.251 AUPRC difference that appears in the paired table is relative to the no-change baseline, whose AUPRC is 0.191; the model's own AUPRC is 0.442.)
* **Epistasis: the bar was not met.** On `combo_seen2` Additive is better than the model on LFC r, AUPRC and PDS (PDS 0.978 vs 0.852). `gain_add` has mean −0.402 and **median −0.297**, and the model beats Additive on 5 of 24 combinations (21%; GraphRidge 3 of 24, 12.5%). The bar set for this metric (median > 0 and a majority of combinations beating Additive) is not reached; the model is closer to the data than the sum of singles only for a minority of combinations. The model does improve on GraphRidge here (mean `gain_add` +0.68 [+0.07, +1.68]), but the medians are about the same (−0.297 vs −0.317).
* **Population-level metrics:** Sinkhorn skill 0.171 overall, against Additive 0.183 and GraphRidge 0.159 (no clear difference; against TrainMean +0.062 [−0.008, +0.123]); `combo_seen2` 0.358 against Additive 0.346. The `[no flow]` ablation scores exactly like ControlMean (zero shift), so all of the shift comes from the flow field.
* **Validation peaks are optimistic.** The best validation PDS (0.8256) and best validation Sinkhorn skill (0.232) are the maxima over 12 validation evaluations (both at flow step 1,000, 41 validation perturbations), i.e. selected optimistically. The test values are 0.818 and 0.171. Report test numbers.
* **Caveats:** one split (seed 42), one training run, one seed, so no estimate of training variance; the five-split baseline results above show how much a subgroup mean moves with the split (16 unseen singles per split); `combo_seen0` has 5 perturbations; intervals are wide and not corrected for the many metrics shown. None of this is evidence for or against causal mechanisms, and it is a benchmark result on one cell line, not a clinical claim.

The step that matters next: one training run per split (five splits, as for the baselines), the median/fraction `gain_add` bar for the seen combinations, and an honest look at why validation flow loss rises after step 1,500 (more regularisation or a smaller field, not more steps).

**Checkpoint.** `best.pt` (310 MB, SHA-256 `e8411678b2d533add9cc2c50caebe88ff085250a55c5a39889421c8ec3b38657`) is too large for git (`*.pt` is git-ignored) and is published as a [GitHub Release asset](https://github.com/AlaEren1/PerturbCFM/releases/tag/v0.1.0-norman2019). Put it in `runs/norman2019/checkpoints/` with `results/norman2019_fullsize/config.yaml` copied to `runs/norman2019/config.yaml`, build the data as in section 5, then `python evaluate.py --run-dir runs/norman2019 --split test`. The checkpoint is bound to the split and data by the data fingerprint (`2271e97ab3bf394e`): `evaluate.py` refuses a mismatch. Verified from a clean download of the release asset: a CPU evaluation on a different machine reproduced the Colab-GPU test results (67 perturbations; group means of PDS, weighted LFC r, DEG AUPRC, Sinkhorn skill, W1 and `gain_add` within 0.008 of the Colab values, per-condition correlation above 0.998; the small differences come from stochastic sampling and GPU/CPU arithmetic).

---

## 7. Using your own data

Checklist (details in `configs/config.yaml`):

1. An `.h5ad` with **raw integer UMI counts** in `layers["counts"]` (or `X`). Log-normalised matrices are refused on purpose, because the negative-binomial likelihood would train on them without error and be meaningless.
2. Inspect `adata.obs` yourself for the perturbation column, the **control label** and the combination separator (default `+`), and for the column(s) that define a *context*; set `data.perturbation_key`, `control_labels`, `combo_separator`, `context_key`.
3. Set `data.n_top_genes` (the default `null` keeps every gene and is meant for the small synthetic file), the CRISPR `default_modality`, and on real data **`data.hvg_min_mean` (about 0.05)**: without a minimum-expression filter the dispersion ranking fills the panel with barely-expressed genes (72% of it on Norman) and the variance-weighted metrics become meaningless.
4. Prior sources are optional and user-supplied (GO annotations as TSV / GMT / GAF, STRING links; a path of `null` means the source is absent). Co-expression from training controls is on by default and is sparse on homogeneous cell lines (46% isolated nodes on Norman), so GO / STRING matter. `scripts/fetch_priors.py` downloads human GO annotations and STRING v12 (high-confidence, gene symbols) with a provenance manifest; `scripts/fetch_norman.py` prepares the Norman data; `configs/norman.yaml` is the worked example. A configured source that yields no edges raises an error instead of silently running without it.
5. **Run the baselines first**, with no model:

```python
from perturb_cfm import PerturbSeqDataModule, PerturbationBenchmarkSuite, load_config

cfg = load_config("configs/smoke.yaml")          # point this at your own config
dm = PerturbSeqDataModule(cfg.data, seed=cfg.seed).setup()
report = PerturbationBenchmarkSuite(dm).run(split="test")   # baselines + split-half noise ceiling, no model needed
print(report.format(("ns_skill", "pearson_w", "pds")))
```

If TrainMean or GraphRidge already approach the noise ceiling on your OOD splits, there is little room for any model to show a benefit, and that is worth knowing before training.

---

## 8. Reproducibility and testing

* Seeds are set from the config (`seed`, `deterministic`); the resolved config, split assignment, gene list, prior graph and data checksum are saved with every run (`runs/<name>/`).
* Checkpoints are written atomically and contain weights, optimiser, EMA, scaler, early-stopping state and RNG state; resume (`--resume auto`) is statistically equivalent to an uninterrupted run, not bit-identical (batch order is not replayed).
* `pytest tests` (77 tests): config validation, leak-free splits and prior graph, baselines, every metric against a known truth (including oracle / null sensitivity controls),
  training (two phases, collapse guard, early stopping, resume, bf16), evaluation CLI.
* `dev_checks/` keeps the exploratory scripts behind the design decisions (for example the β sweep showing latent collapse at `β = 1`).

---

## 9. Limitations and untested paths

* **One full-size model, one split, one training run.** The model result on real data (Norman, seed-42 split) comes from a single training run, so there is no estimate of training variance, and the baselines were run on five splits but the model on one. The 300-step CPU *pilot* (`configs/pilot.yaml`) is a health check, not a result.
* **The model does not clearly beat the simple baselines** (see section 6): on par with Additive on overall PDS, below Additive on seen combinations, below TrainMean on unseen-gene DEG AUPRC. Validation flow loss rises after flow step 1,500, so the checkpoint is early and the model overfits.
* **Untested:** fp16 and bf16 on GPU (the full-size run used fp32 on a Colab T4; bf16 autocast was tested on CPU only); Linux and macOS; `num_workers > 0` through the trainer; validation wall-time at full scale; the conda environment file.
* **Dose** is not modelled (not identifiable here); **joint VAE fine-tuning** during the flow phase is not implemented (`freeze_vae_in_flow=false` raises).
* The data fingerprint does not cover the counts matrix; validation is used both for the GraphRidge penalty and for checkpoint selection, so validation numbers are optimistic (test is used only by `evaluate.py`).
* **Licence:** MIT (see [LICENSE](LICENSE)). It covers this repository's code and documentation; datasets and third-party packages keep their own licences.

---

## 10. Repository layout

```
configs/config.yaml        full-size defaults (typed, strictly validated)      configs/smoke.yaml   CPU smoke test      configs/norman.yaml   real-data example      configs/pilot.yaml   reduced model on Norman
perturb_cfm/               utils.py  dataset.py  model.py  baselines.py  metrics.py  multisplit.py
scripts/                   fetch_norman.py  fetch_priors.py   (download + format data and prior knowledge)    run_multisplit_baselines.py   (run these with `python -I`)
train.py                   two-phase trainer + CLI          evaluate.py   checkpoint evaluation CLI
notebooks/                 01_perturbseq_eda.ipynb          02_trajectory_viz.ipynb
tests/                     pytest suite                     dev_checks/   exploratory / regression scripts
PROJECT_PLAN.md            original specification           PROGRESS.md   decisions, findings, limits, next steps
PerturbCFM_White_Paper.md  short technical write-up of the Norman run and its limits
results/norman2019_fullsize/   evaluation tables, logs, config and split of the full-size Norman run (the checkpoint itself is not in git)
```

**Notebooks** (committed without outputs; they contain no training code and fail with a clear message if a run is missing):

* `01_perturbseq_eda.ipynb`: raw-count gate, UMI overdispersion and zero-inflation, cells per perturbation and the shift they can resolve, control-manifold QC including a train-vs-test control exchangeability check.
* `02_trajectory_viz.ipynb`: integrated latent trajectories and learned velocities, genetic-interaction maps with a reproducibility check, and the PIE / Sinkhorn results read from `evaluate.py`'s output.

---

## 11. References

Biological data and benchmarks

* Norman, T. M. *et al.* Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science* 365(6455):786-793 (2019). doi:10.1126/science.aax4438
* Replogle, J. M. *et al.* Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* 185(14):2559-2575 (2022). doi:10.1016/j.cell.2022.05.013
* Ahlmann-Eltze, C., Huber, W. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nature Methods* 22:1657-1661 (2025). doi:10.1038/s41592-025-02772-6
* Roohani, Y., Huang, K. & Leskovec, J. Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nature Biotechnology* (2023). doi:10.1038/s41587-023-01905-6

Methods

* Lopez, R. *et al.* Deep generative modeling for single-cell transcriptomics. *Nature Methods* 15:1053-1058 (2018). doi:10.1038/s41592-018-0229-2
* Lipman, Y. *et al.* Flow matching for generative modeling. *ICLR* (2023). arXiv:2210.02747
* Tong, A. *et al.* Improving and generalizing flow-based generative models with minibatch optimal transport. *Transactions on Machine Learning Research* (2024). arXiv:2302.00482
* Peebles, W. & Xie, S. Scalable diffusion models with transformers. *ICCV* (2023). arXiv:2212.09748 (adaLN-Zero conditioning)
* Ho, J. & Salimans, T. Classifier-free diffusion guidance. arXiv:2207.12598 (short version at the NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications)
* Brody, S., Alon, U. & Yahav, E. How attentive are graph attention networks? *ICLR* (2022). arXiv:2105.14491 (GATv2)
* Feydy, J. *et al.* Interpolating between optimal transport and MMD using Sinkhorn divergences. *AISTATS*, PMLR 89:2681-2690 (2019). arXiv:1810.08278
* Flamary, R. *et al.* POT: Python Optimal Transport. *Journal of Machine Learning Research* 22(78):1-8 (2021).

---

## 12. Authors and licence

**Author:** Ali Eren Onay, Kocaeli University, Faculty of Medicine.

**Repository:** <https://github.com/AlaEren1/PerturbCFM>

**Licence:** this project uses the **MIT License**. See [LICENSE](LICENSE); Copyright (c) 2026 Ali Eren Onay. The licence covers this repository's code and documentation. Datasets, and the third-party packages listed in `requirements.txt`, keep their own licences.
