# PerturbCFM: a technical note on the Norman 2019 run

**Predicting single-cell transcriptional responses to genetic perturbations with a prior-graph-conditioned, minibatch optimal-transport flow-matching model.**

Ali Eren Onay, Kocaeli University, Faculty of Medicine · Code: <https://github.com/AlaEren1/PerturbCFM> · Version 0.1.0 · December 2026

This is a short, honest write-up of one experiment, not a paper that claims a new state of the art. The full protocol, all tables and the baselines are in [`README.md`](README.md) and [`results/norman2019_fullsize/`](results/norman2019_fullsize/eval_test/report.md).

## Summary

We trained a full-size PerturbCFM model on the Norman et al. (2019) K562 CRISPRa Perturb-seq data and evaluated it on held-out perturbations (unseen single genes and combinations of seen and unseen genes) against four simple baselines. On the test split the model is **competitive with the best simple baselines but does not clearly beat them**:

* overall discrimination (PDS) ties with the sum-of-singletons baseline (0.818 vs 0.817);
* it is modestly better than a graph-regularised linear model (GraphRidge) on weighted LFC correlation and top-gene Wasserstein distance;
* on combinations of two *seen* genes it is **worse** than the sum of singletons (the epistasis bar we set was not reached);
* on unseen genes its DEG AUPRC is **below** that of the training-mean baseline.

One split, one training run, one seed: the intervals are wide, and the result is a benchmark result on one cell line, not a statement about causal mechanisms or clinical use.

## 1. Problem

Given a control cell population and a genetic perturbation (one gene, or two genes combined), predict the distribution of the perturbed cells' expression. The hard cases are *out-of-distribution*: a gene never perturbed in training (`unseen_single`) and combinations, where the two genes may interact non-additively (**epistasis**: one gene masks or amplifies the other). Recent work (Ahlmann-Eltze et al., 2025) found that deep models often fail to beat simple linear baselines, so every comparison here includes them.

## 2. Model

1. **NB-VAE.** A negative-binomial variational autoencoder maps raw UMI counts (2,057 genes after a minimum-expression highly-variable-gene filter) to a 64-dimensional latent space; the count likelihood avoids training on log-normalised values. All 64 latent units stayed active (no posterior collapse). The VAE is frozen in the flow phase.
2. **Epistatic perturbation encoder.** A GATv2 over a prior gene graph (Gene Ontology biological process, STRING v12 at score ≥ 700, and co-expression of training controls), with a Hill-type interaction term for combinations, produces a condition embedding.
3. **Minibatch OT-CFM.** A conditional flow-matching vector field (adaLN-Zero-conditioned network with classifier-free guidance and an exact minibatch optimal-transport coupling per perturbation group) transports control latents to perturbed latents. Sampling uses an adaptive ODE solver (`dopri5`) and the NB decoder.

Parameters: VAE 2.44 M, perturbation encoder 0.47 M, vector field 18.3 M (the "18 M" figure refers to the vector field only).

## 3. Setup

* **Data:** 111,445 cells, one cell line, 67 test perturbations (16 `unseen_single`, 5 `combo_seen0`, 22 `combo_seen1`, 24 `combo_seen2`), a leak-free split with seed 42.
* **Training:** NVIDIA T4, fp32; 3,000 VAE steps, then flow matching with early stopping (budget 20,000; stopped at 6,000 after 10 evaluations without improvement). The checkpoint with the lowest validation flow loss (flow step 1,500) was evaluated. Validation flow loss rose from 0.796 to 0.929 afterwards: the model overfits quickly.
* **Baselines:** ControlMean (no change), TrainMean, Additive (sum of training singletons), GraphRidge, and a split-half noise ceiling.
* **Metrics:** Tier 1 (noise-scaled RMSE skill, weighted LFC correlation), Tier 2 (DEG AUPRC, top-K Jaccard, Perturbation Discrimination Score PDS), Tier 3 (debiased Sinkhorn divergence skill, Wasserstein distance of the top genes, Fano-factor error), and gain over Additive on combinations. Cells are mean ± SEM over perturbations; differences are paired with bootstrap intervals, without multiple-comparison correction.

## 4. Results (test split)

| group (n) | predictor | LFC r (weighted) | DEG AUPRC | PDS | Sinkhorn skill | W1 top (lower is better) |
|---|---|---|---|---|---|---|
| all (67) | TrainMean | 0.489 | 0.553 | 0.500 | 0.109 | 0.452 |
| | Additive | 0.508 | 0.536 | 0.817 | 0.183 | 0.393 |
| | GraphRidge | 0.567 | 0.590 | 0.717 | 0.159 | 0.401 |
| | **PerturbCFM** | **0.612** | 0.587 | **0.818** | 0.171 | **0.302** |
| | noise ceiling | 0.804 | 0.708 | 0.983 | n/a | n/a |
| `unseen_single` (16) | TrainMean | 0.440 | **0.475** | 0.729 | 0.050 | 0.335 |
| | GraphRidge | 0.421 | 0.458 | 0.762 | 0.074 | 0.328 |
| | **PerturbCFM** | **0.461** | 0.442 | **0.808** | −0.028 | **0.292** |
| `combo_seen2` (24) | Additive | **0.854** | **0.767** | **0.978** | 0.346 | 0.366 |
| | **PerturbCFM** | 0.775 | 0.673 | 0.852 | **0.358** | **0.285** |

**Reading it.**

* *Overall:* PDS is a tie with Additive (+0.002 [−0.055, +0.060]) and clearly above GraphRidge (+0.101 [+0.047, +0.157]). Weighted LFC correlation is above GraphRidge (+0.045 [+0.008, +0.083]) and Additive (+0.105 [+0.030, +0.179]). DEG AUPRC is the same as GraphRidge's (−0.003 [−0.021, +0.016]).
* *Unseen genes:* weighted LFC correlation is not distinguishable from TrainMean (+0.021 [−0.036, +0.080]) or GraphRidge (+0.040 [−0.023, +0.121]). The top-20 LFC correlation is higher (0.662 against 0.510 and 0.546), which is a top-gene metric on 16 perturbations. DEG AUPRC is below TrainMean (−0.033 [−0.064, 0.000]), and the Sinkhorn skill is slightly negative.
* *Epistasis:* on `combo_seen2` the sum of singletons is better than the model on LFC correlation, AUPRC and PDS. `gain_add` (1 − SSE_model / SSE_additive) has mean −0.402 and median −0.297; the model beats Additive on 5 of 24 combinations (21%). The pre-set bar (median > 0 and a majority of combinations beating Additive) was **not** met.
* *Population-level metrics:* the Sinkhorn skill is statistically indistinguishable from Additive and GraphRidge overall. The ablation without the flow field scores exactly like "no change", so the whole shift comes from the learned flow.
* *Validation peaks are optimistic:* the best validation PDS (0.8256) and Sinkhorn skill (0.232) occur at one of 12 validation evaluations; the test values are 0.818 and 0.171.

## 5. Limitations

* One split (seed 42), one training run: no estimate of training variance. Across five random splits the *baselines* moved by several hundredths on `unseen_single` (16 perturbations per split), so differences of that size are noise.
* `combo_seen0` has 5 perturbations; `unseen_single` has 16.
* One cell line, one CRISPRa screen. No claim about causal gene regulation, dose-response or clinical value follows from this benchmark.
* The metrics are many and the intervals are not corrected for multiplicity.
* The model overfits after about 1,500 flow steps, so the headline checkpoint is an early one; GPU training was fp32 only (bf16/fp16 untested).

## 6. What would change the conclusion

Training one model per split (five splits) to separate training noise from split noise, regularising the field (smaller field, more dropout, stronger EMA) to delay the overfit, and testing against the `gain_add` bar on seen combinations. If the model still does not beat the sum of singletons there, the honest conclusion is that on this dataset the learned epistatic encoder does not add information beyond additivity.

## References

Norman et al., *Science* 365:786 (2019); Ahlmann-Eltze, Huber & Anders, *Nature Methods* 22:1657 (2025); Lipman et al., ICLR (2023); Tong et al., TMLR (2024); Brody, Alon & Yahav, ICLR (2022); Feydy et al., AISTATS (2019). Full list in the README.
