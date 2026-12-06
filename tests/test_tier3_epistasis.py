"""Tests for the Tier-3 cap and solver fix, the progress counter and ``gain_add`` (epistasis).

Same conventions as test_baselines_metrics.py: unit tests on simulated conditions with a known truth, integration tests on the
small synthetic data module (no real data, nothing written outside pytest's tmp dirs).
"""

from __future__ import annotations

import logging

import numpy as np
import ot
import pytest

from perturb_cfm import baselines as B
from perturb_cfm import metrics as X

from test_baselines_metrics import _log_domain_entropic, make_condition


# =========================================================================== #
# Sinkhorn: a usable scaling-form plan is not thrown away for an equally imprecise log-domain run
# =========================================================================== #
def _problem(seed: int = 3):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(60, 4)), rng.normal(size=(70, 4)) + 0.5
    return x, y, 0.1 * ot.dist(x, y).mean()


def _fake_sinkhorn(monkeypatch, plans: dict):
    """Replace ot.sinkhorn by a stub returning plans[method](real plan); returns the list of methods that were called."""
    real, calls = ot.sinkhorn, []

    def stub(a, b, cost, eps, method="sinkhorn", **kw):
        calls.append(method)
        return plans[method](real(a, b, cost, eps, method="sinkhorn_log", numItermax=5000, stopThr=1e-12), a)

    monkeypatch.setattr(X.ot, "sinkhorn", stub)
    return calls


def _with_row_error(plan: np.ndarray, a: np.ndarray, rel: float) -> np.ndarray:
    bad = plan.copy()
    bad[0] *= 1.0 + rel * a[0] / plan[0].sum()  # row 0 sum off by exactly rel * a[0]
    return bad


def test_scaling_plan_with_error_between_1e4_and_1e3_is_accepted_without_a_log_domain_retry(monkeypatch):
    x, y, eps = _problem()
    primal = _log_domain_entropic(x, y, eps)[0]  # reference first: the stub below replaces ot.sinkhorn
    calls = _fake_sinkhorn(monkeypatch, {"sinkhorn": lambda p, a: _with_row_error(p, a, 5e-4), "sinkhorn_log": lambda p, a: p})
    value = X.OptimalTransportMetrics.entropic_cost(x, y, eps)
    assert calls == ["sinkhorn"]  # before the fix this ran the log-domain solver too (30 s at n = 500 on Norman)
    assert value == pytest.approx(primal, rel=2e-3)


def test_log_domain_fallback_still_runs_when_the_scaling_form_fails_and_a_worse_retry_never_wins(monkeypatch, caplog):
    x, y, eps = _problem()
    primal = _log_domain_entropic(x, y, eps)[0]
    calls = _fake_sinkhorn(monkeypatch, {"sinkhorn": lambda p, a: np.full_like(p, np.nan), "sinkhorn_log": lambda p, a: p})
    value = X.OptimalTransportMetrics.entropic_cost(x, y, eps)
    assert calls == ["sinkhorn", "sinkhorn_log"]
    assert value == pytest.approx(primal, rel=1e-6)

    calls = _fake_sinkhorn(monkeypatch, {"sinkhorn": lambda p, a: _with_row_error(p, a, 5e-3), "sinkhorn_log": lambda p, a: _with_row_error(p, a, 5e-2)})
    with caplog.at_level(logging.WARNING, logger="perturb_cfm.metrics"):
        value = X.OptimalTransportMetrics.entropic_cost(x, y, eps)
    assert calls == ["sinkhorn", "sinkhorn_log"]
    assert "approximate" in caplog.text
    assert value == pytest.approx(primal, rel=2e-2)  # kept the 5e-3 plan, not the 5e-2 one


# =========================================================================== #
# gain_add on simulated conditions with a known truth
# =========================================================================== #
def _bare_evaluator(additive_delta):
    ev = X.PerturbationEvaluator.__new__(X.PerturbationEvaluator)
    ev._additive_for = lambda s: additive_delta
    return ev


def test_gain_add_is_zero_for_additive_one_for_the_data_and_negative_for_a_worse_guess():
    rng = np.random.default_rng(0)
    s, true = make_condition(rng, g=300, n=400, n0=400, n_effect=60, scale=1.0, targets=(0, 1))
    mask = np.ones(300, dtype=bool)
    add = true + rng.normal(0, 0.3, 300)  # the sum of singles misses part of the truth (= epistasis + noise in the singles)
    ev = _bare_evaluator(add)
    assert ev._epistasis_scores(s, add, mask)["gain_add"] == pytest.approx(0.0, abs=1e-12)  # Additive scores exactly 0
    assert ev._epistasis_scores(s, add, mask)["beats_add"] == 0.0  # ... and never "beats" itself (strictly better only)
    assert ev._epistasis_scores(s, true, mask)["beats_add"] == 1.0 and ev._epistasis_scores(s, np.zeros(300), mask)["beats_add"] == 0.0
    assert ev._epistasis_scores(s, s.delta, mask)["gain_add"] == pytest.approx(1.0)
    assert ev._epistasis_scores(s, true, mask)["gain_add"] > 0.5  # knows the true mean shift: beats additivity
    assert ev._epistasis_scores(s, np.zeros(300), mask)["gain_add"] < 0.0  # "no change" is worse than the sum of singles
    scores = ev._epistasis_scores(s, true, mask)
    assert scores["gain_add"] <= scores["gain_add_ceiling"] + 0.1  # an oracle sits at the ceiling up to sampling noise
    assert scores["gain_add_ceiling"] < 1.0


def test_gain_add_is_nan_without_a_full_additive_reference_or_with_a_perfect_one():
    rng = np.random.default_rng(1)
    s, true = make_condition(rng, g=100)
    mask = np.ones(100, dtype=bool)
    out = _bare_evaluator(None)._epistasis_scores(s, true, mask)
    assert np.isnan(out["gain_add"]) and np.isnan(out["gain_add_ceiling"]) and np.isnan(out["beats_add"])
    out = _bare_evaluator(s.delta.copy())._epistasis_scores(s, true, mask)  # SSE(additive) = 0: ratio undefined
    assert np.isnan(out["gain_add"]) and np.isnan(out["beats_add"])


def test_gain_add_ignores_masked_target_genes():
    rng = np.random.default_rng(2)
    s, true = make_condition(rng, g=200, n=300, n0=300)
    add = true + rng.normal(0, 0.2, 200)
    mask = np.ones(200, dtype=bool)
    mask[:5] = False
    wrecked = true.copy()
    wrecked[:5] += 100.0  # a huge error on the masked genes only
    ev = _bare_evaluator(add)
    assert ev._epistasis_scores(s, wrecked, mask)["gain_add"] == pytest.approx(ev._epistasis_scores(s, true, mask)["gain_add"])


# =========================================================================== #
# Integration on the synthetic data module
# =========================================================================== #
@pytest.fixture(scope="module")
def suite_report(datamodule):
    cfg = X.EvalConfig(max_cells=100, tier3_max_cells=40, top_w_genes=15, n_pca=8, pca_cells=1000, progress_every=0)
    return X.PerturbationBenchmarkSuite(datamodule, cfg).run(split="test")


def test_gain_add_is_defined_exactly_for_fully_covered_combinations(suite_report):
    add = suite_report.results["Additive"].per_condition
    covered = add["subgroup"] == "combo_seen2"
    assert covered.sum() > 0, "the synthetic test split has no combo_seen2 condition: the metric cannot be exercised"
    assert add.loc[covered, "gain_add"].notna().all()
    assert add.loc[~covered, "gain_add"].isna().all()  # unseen_single, combo_seen0 / 1: reference is not additivity
    assert np.allclose(add.loc[covered, "gain_add"], 0.0, atol=1e-12)  # Additive scores exactly 0
    assert (add.loc[covered, "beats_add"] == 0.0).all() and add.loc[~covered, "beats_add"].isna().all()
    for name in ("ControlMean", "TrainMean", "GraphRidge"):
        df = suite_report.results[name].per_condition
        assert df.loc[covered, "gain_add"].notna().all() and df.loc[~covered, "gain_add"].isna().all()
        assert (df.loc[covered, "gain_add_ceiling"] <= 1.0).all()
        assert (df.loc[covered, "beats_add"] == (df.loc[covered, "gain_add"] > 0).astype(float)).all()
    assert "gain_add" not in suite_report.results["NoiseCeiling(split-half)"].per_condition.columns  # error-type: no half-sample ceiling
    ceiling = suite_report.results["ControlMean"].per_condition.loc[covered, "gain_add_ceiling"].to_numpy()
    assert np.allclose(ceiling, suite_report.results["Additive"].per_condition.loc[covered, "gain_add_ceiling"].to_numpy())  # predictor-independent


def test_tier3_cap_is_recorded_and_predictor_clouds_share_the_same_rows(datamodule):
    ev = X.PerturbationEvaluator(datamodule, "test", X.EvalConfig(max_cells=100, tier3_max_cells=30, top_w_genes=10, n_pca=6, pca_cells=800, progress_every=0))
    seen = {}
    real = ev.ot.sinkhorn_divergence

    def spy(x, y, eps, f_yy=None):
        seen.setdefault(spy.name, []).append(x.copy())
        return real(x, y, eps, f_yy)

    ev.ot.sinkhorn_divergence = spy
    train = B.summarize_split(datamodule.datasets["train"])
    a, b = B.TrainMeanBaseline().fit(train), B.ControlMeanBaseline().fit(train)
    res = {}
    for pred in (a, b):
        spy.name = pred.name
        res[pred.name] = ev.evaluate(pred)
    assert res["TrainMean"].meta["tier3_max_cells"] == 30 and res["TrainMean"].meta["eval_config"]["tier3_max_cells"] == 30
    # clouds were cut to the cap; their projections differ by (nearly) the same vector in every row <=> identical rows were kept.
    # The first predictor builds each condition's reference (control cloud, then predicted cloud); the second reuses it.
    first, second = seen["TrainMean"][1::2], seen["ControlMean"]
    assert len(first) == len(second) == len(ev.summaries)
    for xa, xb in zip(first, second):
        assert xa.shape[0] == xb.shape[0] <= 30
        # exactly constant up to the baselines' clip of expression at 0; mismatched rows would give ~ the spread of the cloud itself
        assert ((xa - xb).std(axis=0) < 0.1 * xa.std(axis=0)).all()
    # deterministic and independent of evaluation order
    again = ev.evaluate(a)
    assert np.allclose(again.per_condition["sinkhorn"], res["TrainMean"].per_condition["sinkhorn"])


def test_progress_counter_logs_every_n_conditions(datamodule, caplog):
    ev = X.PerturbationEvaluator(datamodule, "test", X.EvalConfig(max_cells=60, top_w_genes=10, n_pca=6, pca_cells=800, tier3=False, progress_every=5))
    with caplog.at_level(logging.INFO, logger="perturb_cfm.metrics"):
        ev.evaluate(B.ControlMeanBaseline().fit(B.summarize_split(datamodule.datasets["train"])))
    lines = [r.getMessage() for r in caplog.records if "conditions scored" in r.getMessage()]
    n = len(ev.summaries)
    assert lines and lines[-1].startswith("[ControlMean]") and f"{n}/{n}" in lines[-1]
    assert len(lines) == n // 5 + (0 if n % 5 == 0 else 1)


def test_eval_config_validates_the_new_fields():
    with pytest.raises(ValueError):
        X.EvalConfig(tier3_max_cells=5)
    with pytest.raises(ValueError):
        X.EvalConfig(progress_every=-1)
