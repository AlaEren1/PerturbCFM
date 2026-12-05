# PerturbCFM: progress and hand-off notes

Last updated: 2026-12-05. Read `PROJECT_PLAN.md` for the design; this file records **what exists, how to run it, what
was decided and why, what is verified and what is not**. If you lose the chat, this is the file to start from.

## Status

STEP 3 (core code) and STEP 4 (notebooks, README, git) are complete. What is missing is **real-data work** (see Next steps).

| file | state |
|---|---|
| `configs/config.yaml`, `perturb_cfm/utils.py` | typed config (strict keys), seeding, EMA, atomic checkpoints, logging |
| `perturb_cfm/dataset.py` | raw-count gate, leak-free HVG/graph/basal expression, OOD splits, samplers, synthetic generator |
| `perturb_cfm/model.py` | `NBManifoldVAE`, `EpistaticGATv2Encoder`, `AdaLNZeroVectorField`, `MinibatchOTSolver`, `PerturbCFM` |
| `perturb_cfm/baselines.py` | ControlMean, **TrainMean (added)**, Additive, GraphRidge |
| `perturb_cfm/metrics.py` | NS-RMSE, PIE metrics, Sinkhorn divergence / W1 / Fano, evaluator, benchmark suite, model adapter |
| `train.py`, `evaluate.py` | two-phase trainer + CLI; checkpoint evaluation CLI with `rich` tables |
| `tests/` | 49 pytest tests (data, baselines, metrics, training, evaluation, repo hygiene); verified in a fresh venv built from the README commands |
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
pytest tests                                   # 49 tests, ~2 min, CPU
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

fp16 and every CUDA path; `num_workers > 0` through the trainer; validation wall-time at real scale; resume is statistically
equivalent, not bit-identical (batch order is not replayed); the data fingerprint covers genes, contexts and split
assignment, **not the counts matrix**; trainer test-isolation is by construction (a source-text test), not a leak experiment;
validation is used twice (GraphRidge alpha, checkpoint selection), so validation numbers are optimistic.

## Next steps (not started)

1. Real data: obtain a Perturb-seq `.h5ad` with raw UMI counts in `layers["counts"]`; inspect `obs`; edit the dataset block of
   `config.yaml`; first run `evaluate.py` on baselines only to see what the benchmark says before trusting the model.
2. DONE: MIT licence chosen by the author (LICENSE, `license` in pyproject.toml), author / affiliation / repository URL added to the README; repository: https://github.com/AlaEren1/PerturbCFM (public).
3. Port the model-side scratch checks (`dev_checks/check_model_units.py`) into `tests/` as pytest.
4. Decide `EvalConfig` placement in the YAML schema.
