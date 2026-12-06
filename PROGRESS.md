# PerturbCFM: progress and hand-off notes

Last updated: 2026-12-06 (session end; see 'Where we stopped' at the bottom). Read `PROJECT_PLAN.md` for the design; this file records **what exists, how to run it, what
was decided and why, what is verified and what is not**. If you lose the chat, this is the file to start from.

## Status

STEP 3 (core code) and STEP 4 (notebooks, README, git) are complete. **A full-size model has been trained once on real Norman data (Colab T4, 2026-12-06): mixed result, see 'Full-size Norman run' below.** Open: one training run per split, the `gain_add` bar, overfitting after flow step 1,500 (see Next steps).

| file | state |
|---|---|
| `configs/config.yaml`, `perturb_cfm/utils.py` | typed config (strict keys), seeding, EMA, atomic checkpoints, logging |
| `perturb_cfm/dataset.py` | raw-count gate, leak-free HVG/graph/basal expression, OOD splits, samplers, synthetic generator |
| `perturb_cfm/model.py` | `NBManifoldVAE`, `EpistaticGATv2Encoder`, `AdaLNZeroVectorField`, `MinibatchOTSolver`, `PerturbCFM` |
| `perturb_cfm/baselines.py` | ControlMean, **TrainMean (added)**, Additive, GraphRidge |
| `perturb_cfm/metrics.py` | NS-RMSE, PIE metrics, Sinkhorn divergence / W1 / Fano, evaluator, benchmark suite, model adapter |
| `train.py`, `evaluate.py` | two-phase trainer + CLI; checkpoint evaluation CLI with `rich` tables |
| `tests/` | 77 pytest tests (data, baselines, metrics, Tier-3 / gain_add, multi-split, training, evaluation, repo hygiene); the first 65 were verified in a fresh venv built from the README commands |
| `dev_checks/` | exploratory/regression scripts and the evidence for design decisions (not pytest) |
| `notebooks/` | `01_perturbseq_eda`, `02_trajectory_viz`: committed WITHOUT outputs, executed end to end in a copy (0 errors); no training code (tested) |
| `README.md`, `configs/smoke.yaml` | PI-facing README (all commands run, numbers measured, references verified by search); 1-minute CPU smoke config |

## Environment (the only one that satisfies every pin)

* **Python 3.13** (scanpy 1.13.0 needs >= 3.13; PyYAML 6.0.2 does not build on 3.14). `environment.yml`, `requirements.txt`
  and `PROJECT_PLAN.md` were updated accordingly.
* The working venv on this machine is `C:\pcfm_313` (created with `uv`, so it has **no pip**; use
  `uv pip install ... --python C:\pcfm_313\Scripts\python.exe`). The package is installed editable (`perturb_cfm`).
* Recreate it: `uv venv --python 3.13 C:\pcfm_313`, then `uv pip install -r requirements.txt` and
  `uv pip install -e . --no-deps`.
* **Run everything from the project root** (relative paths in the config). The Windows console is cp1254: terminal output
  is ASCII-safe; files keep Unicode.

```
pytest tests                                   # 77 tests, ~2 min, CPU
python train.py --config configs/smoke.yaml && python evaluate.py --run-dir runs/smoke   # ~1 min total, synthetic
python train.py --config configs/config.yaml --set train.flow_steps=5000     # --resume auto to continue
python evaluate.py --run-dir runs/perturbcfm_synthetic [--which latest] [--split test]
```

## Decisions and deviations from the plan (each has a reason)

* **Raw counts are required** (NB likelihood). Log-normalised input is rejected by design. The GEARS Norman file has no raw
  counts and will be refused; check `obs` for the real control label / separator before editing the config.
* **Library size is summed over the selected HVGs** (same genes as the decoder softmax), unlike papers that normalise by the
  full transcriptome. Keep in mind when comparing numbers.
* **`beta_kl` default is 0.01, not 1.0.** beta = 1 collapsed the latent to 0 active dims on the synthetic data
  (`dev_checks/sweep_beta.py`); `latent_report()` and a trainer guard now detect this.
* **Pooling** is a sigmoid-gated sum + signed Hill saturation, not softmax attention pooling (a convex average cannot express
  A+B > A). **Dose is not identifiable** in Norman/Replogle data: "dosage" is a learnable per-modality efficacy only. Do not
  write "dose-response" anywhere.
* **CFG** is standard classifier-free guidance: the null token is trained against the perturbed targets, so v(null) is the
  average-perturbation field. "Causal" is a name, not a property. Control-to-control null pairs were considered and declined.
* **Added `TrainMean` baseline**: for unseen perturbations "no change" is a straw man (Ahlmann-Eltze et al., Nat Methods 2025,
  report the training-perturbation mean as the bar; only search snippets of the paper were read).
* **PDS** excludes target genes by default, with pairwise-consistent masking (masking only p's targets inflated PDS).
  **NS-RMSE** of an oracle is ~1, not 0 (observed shifts are noisy): always read it with `ns_rmse_ctrl` / `ns_skill`.
* **Tier 3**: `ot.sinkhorn2` returns only <P,M> (verified), so the debiased divergence adds the entropic term itself; self terms
  use a symmetric Sinkhorn iteration. A generator is compared with `PerturbCFM[no flow]` because baselines reuse real control cells.
* **Training**: bf16 autocast with fp32 latents/KL/targets; the EMA model is validated; `best.pt` follows `train.monitor`
  (default `val/pds`, noisy with few validation perturbations; `val/flow_loss` + mode `min` is the stable alternative).
  `freeze_vae_in_flow=false` is not implemented (raises).

## Measured runtimes (4-thread Windows CPU)

Smoke config: train 48 s, evaluate 20 s. Default config: VAE ~25 it/s, flow **~0.8 it/s** (about 1.1 s/step: ~18M-parameter vector field x 1,024 cells/step), so the
default 3,000 + 20,000 steps is roughly 2 min + ~7 h on this CPU (extrapolation); evaluating a default-size run took 85 s. GPU path untested.

## Notebook findings worth remembering

* GI maps: on the smoke data NO observed interaction profile is reproducible (split-half reliability ~ -0.1; 1 of 42 combinations > 0.3) and the observed GI size recovers
  the planted one only weakly (Spearman ~0.1). A first version ranked a "noise-corrected" magnitude and produced a spurious rho = -0.75 against the model (the corrected value is
  anticorrelated with the noise floor); it was replaced by a profile-based, reliability-checked analysis. Interaction maps need far more cells per condition.
* Tier 3 for a generator vs baselines that reuse real control cells is biased against the generator: read it next to `PerturbCFM[no flow]`.

## Findings so far (all on SYNTHETIC data with priors derived from the planted truth: plumbing, not biology)

* Tiny model (500 + 800 steps) loses to TrainMean and GraphRidge; GraphRidge sits near the split-half reliability limit
  because the synthetic priors are optimistic. No claim about real data can be made yet.
* In the CLI run `best.pt` came from flow step 200 chosen on `val/pds` (7 validation perturbations) while `val/flow_loss`
  kept improving: early stopping on PDS / S_eps is mostly noise at this scale.

## Bugs caught by running things for real (fixed; the regression tests are in `tests/`)

PDS target-exclusion inflation; `ot.sinkhorn2` missing the entropic term; Sinkhorn self-term oscillation (8 s per call);
split-half "ceiling" invalid for NS-RMSE; collapse-guard false positive at step 50; `__main__` logger dropping all progress
lines; `torch.__version__` (a str subclass) breaking `weights_only` checkpoint loading; cp1254 console crash on `↑ ± ε`;
`rich` swallowing `[no flow]`; table cells averaging fewer perturbations than their block n; `--run-dir` depending on the
working directory; "(test)" hard-coded in the report header.

## Known limits / untested

fp16 and bf16 on GPU (the Norman full-size run used fp32 on a Colab T4: that CUDA path now works); `num_workers > 0` through the trainer; validation wall-time at real scale; resume is statistically
equivalent, not bit-identical (batch order is not replayed); the data fingerprint covers genes, contexts and split
assignment, **not the counts matrix**; trainer test-isolation is by construction (a source-text test), not a leak experiment;
validation is used twice (GraphRidge alpha, checkpoint selection), so validation numbers are optimistic.

## Real data: Norman et al. 2019 (scPerturb), baselines only, 2026-12-06

**Data and setup**
* **Source.** Zenodo record 7041849 (scPerturb, CC-BY-4.0). The file `NormanWeissman2019_raw.h5ad` that was first asked for does NOT exist there; the Norman file is
  `NormanWeissman2019_filtered.h5ad` (698.7 MB, md5 c870e6967d91c017d9da827bab183cd6, verified). Its `.X` holds RAW integer UMI counts (checked), 111,445 cells x 33,694 genes.
  Mapping read off the data: `obs["perturbation"]`, control = `control`, separator `_` (105 singles + 131 doubles + control = 237 labels), single context (K562), CRISPRa.
* **Reproduce.** `python -I scripts/fetch_norman.py download|inspect|build` and `python -I scripts/fetch_priors.py --dest data/priors`; config `configs/norman.yaml` (`config.yaml` stays the
  synthetic default). Data are NOT in git (`data/` is ignored). Priors manifest (URLs, sha256, counts) is written to `data/priors/priors_manifest.json`.
* **Memory.** The 2.9 GB sparse matrix needed ~10 GB at peak in the old setup (full normalised copies in HVG selection, two temporaries in the raw-count gate) on a 7.8 GB machine.
  HVG statistics and the gate now run in chunks (tested identical); setup takes ~30 s.
* **Split (seed 42).** train 128 perturbations, val 41, test 67 (16 unseen_single, 5 combo_seen0, 22 combo_seen1, 24 combo_seen2). 3 target genes (C19orf26, C3orf72, KIAA1804) are
  renamed aliases absent from the gene list (unmeasured targets); all three landed in the test singles.

**What the first run exposed, and the fixes (same day)**
* **HVG panel was 72% barely-expressed genes** (control mean log-norm < 0.01) because the Seurat-style ranking had no minimum-expression filter. FIXED: `data.hvg_min_mean`
  (mean RAW UMI per training cell; targets always kept; default 0 = off). Sweep on Norman: thresholds >= 0.02 remove the collapse; 0.05 chosen (0.7% of genes < 0.01, 2.0% < 0.05).
* **Tier-1 variance-weighted metrics were invalid** (tau0^2 = 1e-7, NS-skill down to -1600; noise-ceiling `pearson_w` 0.28 -> 0.90 depending on the floor). With the panel fixed tau0^2 = 4.3e-4,
  0.3% of (condition, gene) pairs have SE^2 < 1e-6 (was 60%), the guard is quiet. The guard (log, result meta, report, evaluate.py) stays for other sparse panels.
* **Prior graph was almost empty** (co-expression only: 46% isolated nodes, 40% of targets with an edge). FIXED by GO (BP, goa_human.gaf: 204k annotations) + STRING v12 (score >= 700,
  236,930 pairs over 16,201 genes, filtered by `scripts/fetch_priors.py`): 2060 nodes, 18,266 fused undirected edges (GO 7,481 / STRING 5,755 / co-expression 6,851), **16.7% isolated nodes,
  93% of target genes with an edge, 75% of the 16 HELD-OUT genes with a GO/STRING edge** (GO 62%, STRING 56%, co-expression 19%). Gene coverage is partial because the dataset uses older symbols.

**Baseline results on the fixed setup (test, 67 perturbations, mean over perturbations; split-half ceiling in brackets)**
* Pearson of the shift, all: TrainMean 0.519, Additive 0.525, GraphRidge 0.595, GraphRidge+PCA10 0.635 [0.851]. Spearman: 0.445 / 0.448 / 0.519 / 0.554 [0.696]. PDS: 0.500 / 0.817 / 0.718 / 0.788 [0.983].
* `combo_seen2`: Additive reaches 0.877 of an 0.890 ceiling (no headroom on total shift; PDS 0.98). `unseen_single` (n = 16): TrainMean 0.458, GraphRidge 0.444, PCA10 0.445 [0.795]; PDS 0.72-0.76 (null 0.73):
  this is where a model could show value.
* **Ablation (same panel, priors off vs on):** GraphRidge minus TrainMean = -0.011 with co-expression only, +0.076 with GO + STRING (Pearson, all); on `unseen_single` -0.039 -> -0.014. So the priors,
  not the HVG fix, put information into the graph; they do not yet help a linear model on unseen genes.
* A total-shift correlation does not test epistasis; a "gain over additive" metric is still missing. One split (seed 42): differences of a few hundredths are noise.

**Not done / open**
* Tier 3 on Norman (Sinkhorn on 67 conditions x 6 predictors did not finish in 13 minutes; the evaluator has no progress counter), any model training on Norman, multiple seeds / splits.
* Incident: the dev-check scripts once wiped `data/` (they did `rmtree(ROOT / "data")`); data were restored (md5 re-verified, results reproduced exactly) and the scripts now delete only
  `data/synthetic` (test-enforced).

## Evaluation rigor, multi-split and pilot (2026-12-06)

**Tier 3 was never slow on average; four conditions were.** Profiled on Norman (67 test conditions): most score in 0.1-0.3 s, but RUNX1T1, ELMSAN1_MAP2K3, CNN1_ETS2 and MAP2K3_MAP2K6 (large effects,
predicted cloud far from the observed one) took 30-70 s. Cause: the scaling-form Sinkhorn ended at a marginal error of ~2e-4, just above the old 1e-4 acceptance bar, so `entropic_cost` ran a 30 s
log-domain retry (n = 500) that ended at the SAME error and then overwrote the first plan. Cell count was not the driver (C19ORF26, 872 cells, took 0.3 s); a cap alone did not remove it either
(C19ORF26 at 200 cells still did a 3 s retry). Fixes (`metrics.py`): accept a finite plan within the existing 1e-3 "approximate" tolerance, keep the better of two plans, retry only on failure;
`EvalConfig.tier3_max_cells = 200` (seeded subsample, same rows for every predictor, recorded in meta / info.json / report header); `progress_every` log line (`evaluate.py` installs the INFO handler).
`max_cells` (500) still decides the control cells every predictor sees, so Tier 1-2 are untouched: verified bit-identical (20 columns x 6 predictors, max abs diff 0.0) against `runs/norman2019_priors_tier12`.
Full baseline benchmark with Tier 3 on, one Norman split: **84 s** (before: > 13 min, unfinished).

**`gain_add` (epistasis).** 1 - SSE(pred, obs) / SSE(additive, obs), non-target genes, defined only when EVERY target has a training singleton (= `combo_seen2`), NaN elsewhere; Additive = 0 exactly.
Rejected on purpose: Pearson(pred - add, obs - add) (both sides share -add; a "no change" predictor scores well on buffering combinations). `gain_add_ceiling` = oracle that knows the true mean shift = an UPPER BOUND
(the additive reference carries the noise of its own singletons, which a model trained on them can only partly remove). The MEAN of `gain_add` is capped at 1 but unbounded below and is dominated by combos where
additivity is near-perfect (per-combo minima -3 to -11): `beats_add` (1 if gain_add > 0) was added so its mean = the fraction of combos that beat Additive; report mean, median and that fraction together. No half-sample ceiling (error-type column, like `ns_*`). Shown in `evaluate.py` as "Gain vs Additive"; the "all" block is combo_seen2 only (marked `n=`).

**Multi-split (`perturb_cfm/multisplit.py`, `scripts/run_multisplit_baselines.py`).** Varies only `data.split.seed` (experiment seed fixed), frees the data between splits, aggregates mean +/- SD of the per-split
subgroup means, `n_per_split`, paired per-split differences. The SD is descriptive (overlapping test sets). A checkpoint is bound to one split by the data fingerprint, so the model needs one training run per split
(`predictors_factory`). Output of the first real run: `runs/norman2019_multisplit/` (5 splits, seeds 42-46, ~6 min total with Tier 3 on).

**Findings, Norman baselines over 5 splits (not a model result):** GraphRidge+PCA10 beats TrainMean on Pearson(all) in 5/5 splits (+0.105 +/- 0.029) but NOT on `unseen_single` (-0.011 +/- 0.013, better in 1/5);
its only edge there is PDS (+0.030 +/- 0.022, 5/5; null ~0.75). `gain_add` on combo_seen2 has a negative MEAN for every baseline in every split (best GraphRidge+PCA10 -0.346 +/- 0.048; oracle bound 0.73-0.79), but the MEDIAN is less extreme (PCA10 -0.17, GraphRidge -0.46) and PCA10 beats Additive on 37% of combos (46/124 pooled, overlapping test sets; GraphRidge 25%, TrainMean 16%, ControlMean 9%): "no baseline beats additivity" would be too strong, "none beats it on average" is right.
`combo_seen0` has 1-8 test perturbations per split: anecdote only. Seed-42 numbers (0.519 / 0.525 / 0.595 / 0.635) are reproduced exactly.

**Pilot (`configs/pilot.yaml`; data block identical to `norman.yaml`).** Real Norman counts, latent 32, vector field 128 x 3, 600 VAE + 300 flow steps, midpoint ODE (10 steps), EMA 0.99. Measured on this CPU:
training **4 min 26 s** (36 s setup, VAE 14 it/s, flow ~2 it/s, three in-training validations of 13-15 s), evaluation ~3 min. Health check passed: 32/32 active latent dims at every report (KL/cell ~50 with beta 0.01),
flow CFM loss 0.46 -> 0.28, val flow loss 0.71 -> 0.56, val PDS 0.52 -> 0.67 (41 val perts: noisy). "Active dims" is a necessary check, not proof the latent is good. On test the pilot sits about at GraphRidge level
on `unseen_single` and below Additive on `combo_seen2` (gain_add -1.32), as expected for 300 flow steps: NOT a result.
`evaluate.py` / `train.py` must be run WITHOUT `python -I` (they import each other from the project root); `-I` is only for `scripts/`.

## Full-size Norman run (Colab T4, fp32, 2026-12-06): mixed result

`configs/norman.yaml` at default size (latent 64, 2,057 genes, params VAE 2.44 M / encoder 0.47 M / vector field 18.3 M), 3,000 VAE steps (64/64 active latent units) + flow, ~22 min incl. validation. `best.pt` = lowest `val/flow_loss`
(flow step 1,500, val flow loss 0.796); early stop at flow step 6,000 (10 evals without improvement in `val/pds` / `val/sinkhorn_skill`); val flow loss then rises to 0.929 (overfits). Evaluated on the seed-42 test split
(67 perts; same split as the baselines), EMA, dopri5, Tier 3 at 200 cells. Records: `results/norman2019_fullsize/` (report.md, per-condition CSVs, config, train.log, metrics.jsonl, splits). `best.pt` (310 MB) is NOT in git (`*.pt`);
published as a GitHub Release asset (tag `v0.1.0-norman2019`, SHA-256 e8411678...b38657); data fingerprint `2271e97ab3bf394e`.

Test results (mean +/- SEM): all-67 PDS 0.818 vs Additive 0.817 (+0.002 [-0.055, +0.060]) and GraphRidge 0.717 (+0.101 [+0.047, +0.157]); weighted LFC r 0.612 vs 0.508 / 0.567; W1 top 0.302 vs 0.393 / 0.401; AUPRC 0.587 vs GraphRidge 0.590 (tie).
`unseen_single` (16): LFC r (w) 0.461 vs TrainMean 0.440 / GraphRidge 0.421 (not distinguishable), top-20 LFC r 0.662 vs 0.510 / 0.546 (CI above 0, top-gene metric), DEG AUPRC 0.442 BELOW TrainMean 0.475 (-0.033 [-0.064, 0.000]),
Sinkhorn skill -0.028. `combo_seen2` (24): Additive beats the model on LFC r (0.854 vs 0.775), AUPRC and PDS (0.978 vs 0.852); `gain_add` mean -0.402, **median -0.297**, 5/24 (21%) beat Additive: **the epistasis bar (median > 0, majority beat Additive) is NOT met**.
`[no flow]` = ControlMean exactly (the whole shift is the flow field).

Corrections to numbers that circulated before the files were read: the "PDS 0.825" and "Sinkhorn skill 0.232" are the best of 12 VALIDATION evaluations (both at flow step 1,000; 41 val perturbations), the test values are 0.818 / 0.171; "LFC r 0.662" is the top-20 LFC r
(weighted LFC r is 0.461); "AUPRC 0.251" is the paired difference to the no-change baseline (AUPRC 0.191), the model's AUPRC is 0.442 and TrainMean beats it; baseline PDS is 0.817 (Additive) / 0.717 (GraphRidge), not ~0.40 / ~0.55. Training step numbers in the log
are flow steps (checkpoint file names add the 3,000 VAE steps). One split, one training run, one seed: no estimate of training variance.

## Next steps

1. DONE once (Colab T4, fp32, split seed 42): see 'Full-size Norman run'. Next: one training run per split (seeds 42-46) via `run_multisplit(..., predictors_factory=...)` to separate training noise from split noise, and bf16/fp16 on GPU.
2. The bar on `combo_seen2`: `gain_add` median > 0 AND a majority of combos with `beats_add` = 1 (best baseline so far: median -0.17, fraction 0.37), with the mean reported alongside (a mean > 0 alone could hide a near-additive combo missed badly). On `unseen_single`: beat TrainMean / GraphRidge on the shift correlation (all ~0.42-0.43). Judge on several splits (one training run per split).
2b. Overfitting: val flow loss is lowest at flow step 1,500 and rises afterwards (0.796 -> 0.929): try a smaller field / more dropout / lower flow_lr, and check whether `monitor: val/flow_loss` is the right selector (val PDS peaked at step 1,000).
3. Port the model-side scratch checks (`dev_checks/check_model_units.py`) into `tests/` as pytest.
4. Decide `EvalConfig` placement in the YAML schema.
5. The improvement plan below ('Where we stopped').

## Where we stopped (2026-12-06, end of session) and the plan to close the gap

**State.** Everything is pushed (HEAD at the time of writing: see `git log`). The full-size model is trained once, evaluated on the seed-42 test split, documented (README section 6, `PerturbCFM_White_Paper.md`,
`results/norman2019_fullsize/`) and its checkpoint is a GitHub Release (`v0.1.0-norman2019`, SHA-256 e8411678...b38657). The release asset was re-downloaded and re-evaluated on a CPU (different machine, data
fingerprint check passed): group means within 0.008 of the Colab GPU run, per-condition correlation above 0.998 (PDS 0.8200 vs 0.8184, weighted LFC r 0.6122 vs 0.6121, DEG AUPRC 0.5884 vs 0.5867, Sinkhorn skill
0.1690 vs 0.1707, W1 top 0.3020 vs 0.3021, gain_add -0.3985 vs -0.4024). The Colab runtime was closed afterwards; nothing in it is needed (data and priors re-download with `scripts/fetch_norman.py` /
`scripts/fetch_priors.py`; the intermediate phase-1 checkpoints and the `norman2019_pilot_gpu` logs were not kept, they are cheap to recreate: ~22 min on a T4).

**Honest verdict to keep in mind.** Mixed: a tie with Additive overall (PDS 0.818 vs 0.817), better than GraphRidge on LFC r / W1, WORSE than Additive on seen combinations, BELOW TrainMean on unseen-gene DEG
AUPRC. One split, one run, one seed. The numbers first quoted from the Colab session ("crushed the baselines", 0.825, 0.232, 0.662, 0.251) were wrong or mislabeled; see the corrections above.

**Diagnosis (hypotheses, not yet tested).**
1. Seen combinations: Additive is already near the noise ceiling there (PDS 0.978), so any model that re-generates the population adds sampling + latent-decoding error on top. The model has to predict only the DEVIATION from the sum of singles.
2. Overfitting: 18.3 M vector-field parameters against ~130 training perturbations; val flow loss is best at flow step 1,500 and rises afterwards. The validation set has only 41 perturbations (8 of them `combo_seen2`), so the selection metric is noisy.
3. Unseen genes: GO / STRING / co-expression priors carry little signal for a never-seen gene; only 16 test perturbations, so differences of a few hundredths are noise (baselines moved by that much across 5 random splits).

**Proposed plan, in order (proposed by Claude, NOT yet agreed or started; the user will decide the priority).**
(a) Additive-residual parametrisation + a smaller / more regularised field (dropout, weight decay, lower flow_lr, stronger EMA); one small experiment on a Colab T4 (~22 min). This targets the `gain_add` bar directly and cannot do much worse than Additive by construction.
(b) If (a) helps: the five-split protocol (one model per split, seeds 42-46), reported with paired bootstrap CIs.
(c) Ablations that answer the scientific question: encoder without the graph (learned embeddings only), without the Hill interaction term, with the additive residual. If the graph encoder adds nothing, that is a finding.
(d) Only if unseen genes stay the blocker: a better gene representation (e.g. pretraining on a larger K562 Perturb-seq screen such as Replogle's, then fine-tuning on Norman). Large project, not first.
(e) Engineering: optional 'Run on Colab' section in the README, CI, port `dev_checks/check_model_units.py` to pytest.

**Rules to keep.** Fix the success bar BEFORE looking at test numbers (`gain_add` median > 0 and a majority of `combo_seen2` combinations beating Additive; on `unseen_single`, beat TrainMean / GraphRidge on the shift
correlation and AUPRC). Do not tune on the test split: choose hyper-parameters and the checkpoint on validation only (and treat the 41-perturbation validation set as noisy). Read result files before writing numbers into public docs. No "causal" / "dose-response" claims.

**To resume.** Read this file, then `README.md` section 6. Local env: `C:\pcfm_313`. For a GPU run: Colab Pro T4, clone the repo, install `requirements.txt`, run `scripts/fetch_norman.py` and `scripts/fetch_priors.py`,
then `python train.py --config configs/norman.yaml` (fp32 is the default `amp: none`; the run dir is `runs/<name>` from the config; no `python -I` for `train.py` / `evaluate.py`); evaluation: `python evaluate.py --run-dir <run> --split test`. Backups: `C:\PerturbCFM_backup\` (see its RESTORE.md).
