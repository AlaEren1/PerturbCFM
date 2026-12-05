# dev_checks: exploratory and regression scripts (NOT part of the test suite)

These were written during development and are kept so the evidence behind the design decisions is reproducible.
`pytest tests` is the real test suite; these scripts are scratch tools and have two caveats:

* They locate the repository root from their own location (`Path(__file__).resolve().parents[1]`) and import siblings
  (`check_model_e2e` imports `check_model_units`), so run them from this folder or with it on `sys.path`.
* Run them one at a time from the project root: `check_batch1.py` writes its synthetic data to the relative path `data/synthetic/`, and
  several remove that folder when they finish. They remove ONLY `data/synthetic/` (an earlier version deleted all of `data/`, which wiped
  a real dataset; a test now forbids that). Keep real data anywhere else under `data/`.

| script | what it shows |
|---|---|
| `check_batch1.py` | config round-trip / strict keys, EMA, atomic checkpoints, parser, splits, sampler, raw-count gate |
| `check_leak_and_workers.py` | scrambling held-out cells leaves HVGs/graph/basal expression unchanged (leak test); 2-worker spawn loader |
| `check_scale_and_guards.py` | G=3000 graph invariants, independent co-expression check, GAF/STRING guards |
| `check_model_units.py` | adaLN-Zero exact identity at init, OT vs Hungarian, encoder invariances, NB likelihood vs scipy, CFG algebra |
| `check_model_e2e.py` | tiny two-phase training, generation, checkpoint round-trip |
| `sweep_beta.py` | **beta_kl = 1 collapses the VAE latent (0 active dims); 0.01 / 0.001 do not** (the evidence for the default) |
| `explore_suite.py` | trains a tiny model and runs the whole benchmark suite |
| `explore_train.py` | trainer smoke run; `beta` mode shows which beta trips the collapse guard |
| `sk_probe*.py` | Sinkhorn convergence / timing study (why `stopThr=1e-7` and the symmetric self-term solver) |
| `amp_probe.py` | bf16 autocast behaviour of the model (found the fp32-precision leaks) |
| `dopri_probe.py` | dopri5 returns the zero-field start point only to ~3e-6 in float32 (torchdiffeq interpolation) |
