"""Tests for perturb_cfm.baselines and perturb_cfm.metrics.

Unit tests use simulated conditions with a KNOWN truth, so each metric is shown to behave correctly and to
discriminate (oracle vs null). Integration tests use the small synthetic data module from conftest.py.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import ot
import pytest
import scipy.stats as st
import torch
from scipy.stats import wasserstein_distance
from sklearn.linear_model import Ridge

from perturb_cfm import baselines as B
from perturb_cfm import metrics as X


# =========================================================================== #
# Simulated conditions with a known truth
# =========================================================================== #
def make_condition(rng, g=400, n=60, n0=80, n_effect=40, scale=1.0, context=0, pert_id=0, targets=()):
    """Observed shift = planted true shift + sampling noise with exactly the variance PseudobulkNoiseScaler assumes."""
    base = rng.uniform(0.2, 2.0, g)
    sd = rng.uniform(0.3, 1.0, g)
    true = np.zeros(g)
    true[:n_effect] = rng.choice([-1.0, 1.0], n_effect) * scale * rng.uniform(0.7, 1.3, n_effect)
    obs = true + rng.normal(0.0, sd * np.sqrt(1 / n + 1 / n0))
    cols = np.asarray(targets, dtype=np.int64)
    summary = B.ConditionSummary(
        context=context, pert_id=pert_id, key=f"P{pert_id}", subgroup="unseen_single", split="test",
        targets=tuple((f"G{c}", 0) for c in cols), node_index=np.pad(cols, (0, 2 - len(cols))), modality=np.zeros(2, dtype=np.int64),
        mask=np.arange(2) < len(cols), n_cells=n, mean=base + obs, var=sd**2, ctrl_mean=base, ctrl_var=sd**2, n_ctrl=n0,
    )
    return summary, true


# =========================================================================== #
# Request / leakage structure
# =========================================================================== #
def test_prediction_request_has_no_observed_perturbed_fields():
    assert set(B.PredictionRequest.field_names()) == {
        "context", "pert_id", "key", "targets", "node_index", "modality", "mask", "ctrl_lognorm", "ctrl_libsize", "need_cells",
    }


def test_fit_rejects_wrong_splits(datamodule):
    train = B.summarize_split(datamodule.datasets["train"])
    test = B.summarize_split(datamodule.datasets["test"])
    with pytest.raises(ValueError, match="TRAIN"):
        B.TrainMeanBaseline().fit(test)
    with pytest.raises(ValueError, match="test"):
        B.TrainMeanBaseline().fit(train, val=test)


# =========================================================================== #
# Baselines
# =========================================================================== #
@pytest.fixture(scope="module")
def summaries(datamodule):
    return {s: B.summarize_split(datamodule.datasets[s]) for s in ("train", "val", "test")}


def _request(summary, g):
    return B.PredictionRequest.from_summary(summary, np.zeros((5, g), np.float32), np.ones(5, np.float32))


def test_control_mean_and_train_mean(summaries):
    train, test = summaries["train"], summaries["test"]
    g = train[0].n_genes
    cm = B.ControlMeanBaseline().fit(train)
    assert np.all(cm.predict(_request(test[0], g)).delta == 0)
    tm = B.TrainMeanBaseline().fit(train)
    for ctx in {s.context for s in test}:
        manual = np.mean([s.delta for s in train if s.context == ctx], axis=0)
        req = _request(next(s for s in test if s.context == ctx), g)
        assert np.allclose(tm.predict(req).delta, manual)


def test_additive_is_sum_of_training_singletons_and_null_without_information(summaries):
    train, test = summaries["train"], summaries["test"]
    g = train[0].n_genes
    add = B.AdditiveGeneBaseline(cross_context=False).fit(train)
    singles = {(s.targets[0], s.context): s.delta for s in train if s.n_targets == 1}
    combos = [s for s in test if s.n_targets == 2 and all((t, s.context) in singles for t in s.targets)]
    assert combos, "fixture should contain a combination whose singletons are both in train"
    for s in combos[:5]:
        expect = singles[(s.targets[0], s.context)] + singles[(s.targets[1], s.context)]
        assert np.allclose(add.predict(_request(s, g)).delta, expect)
        assert add.coverage(_request(s, g)) == (2, 2)
    unseen = [s for s in test if s.subgroup == "unseen_single"]
    assert unseen
    for s in unseen:
        req = _request(s, g)
        assert add.coverage(req)[0] == 0 and np.all(add.predict(req).delta == 0)  # degenerates to ControlMean


def test_graph_ridge_recovers_a_planted_linear_map():
    rng = np.random.default_rng(0)
    n_nodes, f, g = 60, 6, 30
    feats = rng.normal(size=(n_nodes, f))
    w = rng.normal(size=(f, g))

    def cond(i, node_ids, split):
        delta = feats[list(node_ids)].sum(0) @ w + rng.normal(0, 0.02, g)
        zeros = np.zeros(g)
        return B.ConditionSummary(0, i, f"P{i}", "train" if split == "train" else "unseen_single", split, tuple((f"G{n}", 0) for n in node_ids),
                                  np.pad(np.array(node_ids), (0, 2 - len(node_ids))), np.zeros(2, dtype=np.int64), np.arange(2) < len(node_ids),
                                  50, delta, np.ones(g), zeros, np.ones(g), 50)

    train = [cond(i, [i % 40] if i < 40 else [i % 40, (i * 7) % 40], "train") for i in range(70)]
    val = [cond(100 + i, [40 + i], "val") for i in range(8)]
    held = [cond(200 + i, [48 + i], "test") for i in range(8)]
    ridge = B.GraphRidgeBaseline(feats, n_contexts=1, n_modalities=1).fit(train, val)
    assert "validation" in ridge.alpha_source_
    r = np.mean([np.corrcoef(ridge.predict(_request(s, g)).delta, s.delta)[0, 1] for s in held])
    assert r > 0.95, f"ridge failed to recover a planted linear map on unseen genes (r={r:.2f})"
    # the final model is fit on TRAIN only: it must equal a manual Ridge(alpha_) fit on the standardised train features
    x = (ridge._matrix(train) - ridge._mu) / ridge._sd
    manual = Ridge(alpha=ridge.alpha_).fit(x, np.stack([s.delta for s in train]))
    req = _request(held[0], g)
    xh = (ridge._features(req.node_index, req.modality, req.mask, 0, req.columns) - ridge._mu) / ridge._sd
    assert np.allclose(ridge.predict(req).delta, manual.predict(xh[None])[0])


def test_graph_ridge_cv_branch_and_pca_block(summaries, datamodule):
    train = summaries["train"]
    ridge = B.GraphRidgeBaseline.from_graph(datamodule.graph, datamodule.n_contexts, pca_dim=5).fit(train)  # no val -> grouped CV
    assert "CV" in ridge.alpha_source_ and ridge.name == "GraphRidge+PCA5"
    out = ridge.predict(_request(summaries["test"][0], train[0].n_genes)).delta
    assert np.isfinite(out).all()


def test_baselines_ignore_test_expression(datamodule):
    """Scrambling every test-split perturbed cell must not change any baseline prediction."""
    dm = copy.deepcopy(datamodule)
    test_ds = dm.datasets["test"]
    rows = test_ds.rows[test_ds.pert_id >= 0]
    counts = dm.store.counts.tolil() if False else dm.store.counts  # in-place edit of the CSR data
    rng = np.random.default_rng(0)
    for r in rows:
        lo, hi = counts.indptr[r], counts.indptr[r + 1]
        counts.data[lo:hi] = rng.permutation(counts.data[lo:hi]) * 3 + 1

    before = {}
    for name, ds in (("train", datamodule.datasets["train"]), ("val", datamodule.datasets["val"])):
        before[name] = B.summarize_split(ds)
    after = {n: B.summarize_split(dm.datasets[n]) for n in ("train", "val")}
    g = before["train"][0].n_genes
    probe = B.summarize_split(datamodule.datasets["test"])[:6]
    for make in (lambda dmod: B.TrainMeanBaseline(), lambda dmod: B.AdditiveGeneBaseline(), lambda dmod: B.GraphRidgeBaseline.from_graph(dmod.graph, dmod.n_contexts)):
        a = make(datamodule).fit(before["train"], before["val"])
        b = make(dm).fit(after["train"], after["val"])
        for s in probe:
            assert np.array_equal(a.predict(_request(s, g)).delta, b.predict(_request(s, g)).delta)


# =========================================================================== #
# Tier 1
# =========================================================================== #
def test_welch_pvalues_match_manual_formula_and_bh(summaries):
    s = summaries["test"][0]
    p = X.PIEEvaluator.welch_pvalues(s)
    a, b = s.var / s.n_cells, s.ctrl_var / s.n_ctrl
    t = s.delta / np.sqrt(a + b)
    df = (a + b) ** 2 / (a**2 / (s.n_cells - 1) + b**2 / (s.n_ctrl - 1))
    ok = (a + b) > 0
    assert np.allclose(p[ok], 2 * st.t.sf(np.abs(t[ok]), df[ok]), rtol=1e-6, atol=1e-12)
    pie = X.PIEEvaluator(fdr=0.05)
    mask = np.ones(s.n_genes, bool)
    q, is_deg = pie.deg_calls(s, mask)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    manual = np.minimum.accumulate(ranked[::-1])[::-1][np.argsort(order)]
    assert np.allclose(q, np.minimum(manual, 1.0))
    mask[:10] = False  # masked genes can never be DEGs and do not enter BH
    _, is_deg_masked = pie.deg_calls(s, mask)
    assert not is_deg_masked[:10].any()


def test_ns_rmse_oracle_is_about_one_and_null_is_worse():
    rng = np.random.default_rng(1)
    s, true = make_condition(rng, scale=1.0)
    scaler = X.PseudobulkNoiseScaler(variance_floor=0.0)
    scaler.fit([s])
    sigma, mask = scaler.sigma(s), np.ones(s.n_genes, bool)
    oracle = scaler.score(s, true, sigma, mask, (20,))
    null = scaler.score(s, np.zeros(s.n_genes), sigma, mask, (20,))
    assert 0.9 < oracle["ns_rmse"] < 1.1, "an oracle knowing the true shift scores ~1, not 0, because observed shifts are noisy"
    assert null["ns_rmse"] > 1.5 and oracle["ns_skill"] > 0.5
    assert abs(null["ns_skill"]) < 1e-12 and null["ns_rmse"] == pytest.approx(null["ns_rmse_ctrl"])
    assert oracle["pearson_w"] > 0.9 and null["pearson_w"] == 0.0  # constant prediction -> 0 by convention


def test_variance_floor_is_estimated_from_train_only(summaries):
    scaler = X.PseudobulkNoiseScaler().fit(summaries["train"])
    pooled = np.concatenate([s.squared_error() for s in summaries["train"]])
    assert scaler.tau0_sq == pytest.approx(np.quantile(pooled[pooled > 0], 0.25))
    with pytest.raises(RuntimeError):
        X.PseudobulkNoiseScaler().sigma(summaries["test"][0])


def test_weighted_pearson_matches_numpy():
    rng = np.random.default_rng(2)
    a, b, w = rng.normal(size=50), rng.normal(size=50), rng.uniform(0.1, 3, 50)
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    manual = np.sum(w * (a - ma) * (b - mb)) / np.sqrt(np.sum(w * (a - ma) ** 2) * np.sum(w * (b - mb) ** 2))
    assert X._pearson(a, b, w) == pytest.approx(manual)
    assert X._pearson(a, b) == pytest.approx(np.corrcoef(a, b)[0, 1])
    assert X._pearson(np.ones(10), rng.normal(size=10)) == 0.0
    assert X._spearman(a, b) == pytest.approx(st.spearmanr(a, b)[0])


# =========================================================================== #
# Tier 2
# =========================================================================== #
def test_pds_perfect_constant_shuffled():
    rng = np.random.default_rng(3)
    n, g = 40, 200
    truth = rng.normal(size=(n, g)) * rng.uniform(0.5, 2.0, (n, 1))
    include = np.ones((n, g), bool)
    assert np.all(X.PIEEvaluator.pds(truth, truth, include) == 1.0)
    # "no change" has no perturbation-specific information: over all conditions the average is exactly 1/2
    assert X.PIEEvaluator.pds(np.zeros((n, g)), truth, include).mean() == pytest.approx(0.5, abs=1e-12)
    constant = np.tile(rng.normal(size=g), (n, 1))
    assert abs(X.PIEEvaluator.pds(constant, truth, include).mean() - 0.5) < 0.1
    shuffled = truth[rng.permutation(n)]
    assert abs(X.PIEEvaluator.pds(shuffled, truth, include).mean() - 0.5) < 0.12
    assert np.isnan(X.PIEEvaluator.pds(truth[:1], truth[:1], include[:1])).all()


def test_pds_target_exclusion_removes_the_self_effect_shortcut():
    rng = np.random.default_rng(4)
    n, g = 40, 120
    truth = rng.normal(size=(n, g)) * 0.3
    for i in range(n):
        truth[i, i] -= 6.0  # every perturbation knocks down its own gene
    self_only = np.zeros((n, g))
    for i in range(n):
        self_only[i, i] = truth[i, i]  # a predictor that only knows "the target goes down"
    include_all = np.ones((n, g), bool)
    include_ex = include_all.copy()
    include_ex[np.arange(n), np.arange(n)] = False
    with_targets = X.PIEEvaluator.pds(self_only, truth, include_all).mean()
    without = X.PIEEvaluator.pds(self_only, truth, include_ex).mean()
    assert with_targets > 0.9 and abs(without - 0.5) < 0.12


def test_pie_scores_oracle_vs_null_and_tie_breaking():
    rng = np.random.default_rng(5)
    s, true = make_condition(rng, g=400, n_effect=20, scale=3.0)  # the 20 effect genes are the FIRST 20 indices
    scaler = X.PseudobulkNoiseScaler(variance_floor=0.0).fit([s])
    sigma, mask = scaler.sigma(s), np.ones(s.n_genes, bool)
    pie = X.PIEEvaluator(fdr=0.05, top_k=(20,))
    _, is_deg = pie.deg_calls(s, mask)
    assert is_deg.sum() >= 15
    oracle = pie.score(s, true, sigma, mask, is_deg)
    null = pie.score(s, np.zeros(s.n_genes), sigma, mask, is_deg)
    assert oracle["deg_auprc"] > 0.9 and oracle["sign_concordance"] > 0.95 and oracle["jaccard_top20"] > 0.7
    assert null["deg_auprc"] == pytest.approx(null["deg_prevalence"])  # all-tied scores -> AUPRC = prevalence (chance)
    assert null["sign_concordance"] == 0.0 and null["lfc_spearman"] == 0.0
    # DEGs sit at the lowest indices: an index-order tie break would score ~1 for a constant predictor
    jac = []
    for pid in range(30):
        s2 = dataclasses.replace(s, pert_id=pid)
        jac.append(pie.score(s2, np.zeros(s.n_genes), sigma, mask, is_deg)["jaccard_top20"])
    assert np.mean(jac) < 0.15, "tie-breaking is index-ordered instead of random"


def test_no_degs_gives_nan_not_zero():
    rng = np.random.default_rng(6)
    s, _ = make_condition(rng, n_effect=0)
    scaler = X.PseudobulkNoiseScaler(variance_floor=0.0).fit([s])
    pie = X.PIEEvaluator(fdr=0.001)
    mask = np.ones(s.n_genes, bool)
    _, is_deg = pie.deg_calls(s, mask)
    out = pie.score(s, np.zeros(s.n_genes), scaler.sigma(s), mask, is_deg)
    if is_deg.sum() == 0:
        assert np.isnan(out["deg_auprc"]) and np.isnan(out["jaccard_top20"])


# =========================================================================== #
# Tier 3
# =========================================================================== #
def _log_domain_entropic(x, y, eps):
    n, m = len(x), len(y)
    a, b = np.full(n, 1 / n), np.full(m, 1 / m)
    cost = ot.dist(x, y)
    plan, log = ot.sinkhorn(a, b, cost, eps, method="sinkhorn_log", numItermax=20000, stopThr=1e-12, log=True)
    primal = (plan * cost).sum() + eps * (plan * np.log(plan / np.outer(a, b))).sum()
    dual = eps * (np.sum(a * (log["log_u"] - np.log(a))) + np.sum(b * (log["log_v"] - np.log(b))))
    return primal, dual, plan, cost


def test_entropic_cost_is_primal_equals_dual_and_pot_sinkhorn2_is_not_it():
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(80, 4)), rng.normal(size=(90, 4)) + 0.7
    eps = 0.1 * ot.dist(x, y).mean()
    primal, dual, plan, cost = _log_domain_entropic(x, y, eps)
    assert primal == pytest.approx(dual, rel=1e-6)
    assert X.OptimalTransportMetrics.entropic_cost(x, y, eps) == pytest.approx(primal, rel=1e-6)  # fast scaling path == log domain
    a, b = np.full(80, 1 / 80), np.full(90, 1 / 90)
    pot_value = float(ot.sinkhorn2(a, b, cost, eps, method="sinkhorn_log", numItermax=20000, stopThr=1e-12))
    assert pot_value == pytest.approx((plan * cost).sum(), rel=1e-9)  # POT returns <P, M> only (no entropic term)
    assert abs(pot_value - primal) > 1e-3 * primal


def test_symmetric_self_term_matches_log_domain_reference():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(120, 5))
    eps = 0.05 * ot.dist(x, x).mean()
    primal, dual, _, _ = _log_domain_entropic(x, x, eps)
    assert primal == pytest.approx(dual, rel=1e-6)
    assert X.OptimalTransportMetrics.self_entropic_cost(x, eps) == pytest.approx(primal, rel=1e-5)


def test_sinkhorn_divergence_is_debiased_symmetric_and_monotone():
    rng = np.random.default_rng(8)
    m = X.OptimalTransportMetrics(reg=0.05)
    x = rng.normal(size=(300, 3))
    eps = 0.05 * ot.dist(x, x).mean()
    assert m.sinkhorn_divergence(x, x, eps) == pytest.approx(0.0, abs=1e-5)  # general vs symmetric solver, ~1e-6 tolerance
    y0 = rng.normal(size=(300, 3))
    s_same = m.sinkhorn_divergence(x, y0, eps)
    assert -1e-6 < s_same < 0.35  # same distribution: small finite-sample bias only
    assert m.sinkhorn_divergence(x, y0, eps) == pytest.approx(m.sinkhorn_divergence(y0, x, eps), rel=1e-6)
    shifts = [0.0, 0.5, 1.0, 2.0]
    vals = [m.sinkhorn_divergence(x, y0 + np.array([d, 0, 0]), eps) for d in shifts]
    assert all(np.diff(vals) > 0)
    w2sq = 1.5**2  # exact squared W2 of a mean shift of 1.5
    assert 0.7 * w2sq < m.sinkhorn_divergence(x, y0 + np.array([1.5, 0, 0]), eps) < 1.4 * w2sq


def test_gene_wasserstein_matches_scipy_and_exact_emd():
    rng = np.random.default_rng(9)
    pred, obs = rng.normal(size=(120, 6)), rng.normal(size=(90, 6)) * 1.5 + 0.3
    cols = np.arange(6)
    w1, w2 = X.OptimalTransportMetrics.gene_wasserstein(pred, obs, cols)
    assert w1 == pytest.approx(np.mean([wasserstein_distance(pred[:, j], obs[:, j]) for j in cols]), rel=1e-9)
    a, b = np.full(120, 1 / 120), np.full(90, 1 / 90)
    exact = [np.sqrt(ot.emd2(a, b, (pred[:, [j]] - obs[:, j][None]) ** 2)) for j in cols]
    assert w2 == pytest.approx(np.mean(exact), rel=1e-6)


def test_fano_error_is_zero_for_identical_clouds_and_log4_for_doubled_sd():
    rng = np.random.default_rng(10)
    obs = rng.gamma(2.0, 1.0, size=(400, 30))
    m = X.OptimalTransportMetrics(fano_min_mean=0.05)
    genes = np.arange(30)
    assert m.fano_error(obs, obs, genes) == 0.0
    centered = obs.mean(0) + 2.0 * (obs - obs.mean(0))  # variance x4, mean unchanged
    assert m.fano_error(centered, obs, genes) == pytest.approx(np.log(4.0), abs=0.03)


# =========================================================================== #
# Integration on the synthetic data module
# =========================================================================== #
@pytest.fixture(scope="module")
def evaluator(datamodule):
    return X.PerturbationEvaluator(datamodule, "test", X.EvalConfig(max_cells=100, top_w_genes=20, n_pca=10, pca_cells=1500))


@pytest.fixture(scope="module")
def control_result(evaluator, summaries):
    return evaluator.evaluate(B.ControlMeanBaseline().fit(summaries["train"]))


def test_control_mean_is_the_null_level(control_result):
    df = control_result.per_condition
    assert np.allclose(df["ns_rmse"], df["ns_rmse_ctrl"]) and np.allclose(df["ns_skill"], 0.0)
    assert np.allclose(df["sinkhorn"], df["sinkhorn_ctrl"]) and np.allclose(df["sinkhorn_skill"], 0.0)
    for _, group in df.groupby("context"):  # PDS with all genes: the null averages exactly 1/2 within a context
        assert group["pds_with_targets"].mean() == pytest.approx(0.5, abs=1e-9)


def test_split_half_ceiling_has_signal_and_blank_error_columns(evaluator, control_result):
    ceiling = evaluator.noise_ceiling()
    df = ceiling.per_condition
    assert df["ns_rmse"].isna().all() and df["ns_skill"].isna().all() and "sinkhorn" not in df.columns
    assert df["pearson_w"].mean() > control_result.per_condition["pearson_w"].mean() + 0.05
    assert df["pds_with_targets"].mean() > 0.6


def test_predictors_are_scored_on_identical_inputs(evaluator, summaries):
    s = evaluator.summaries[0]
    r1, r2 = evaluator.request(s), evaluator.request(s)
    assert r1.ctrl_lognorm is r2.ctrl_lognorm  # one cached, seeded control subsample shared by every predictor
    assert r1.ctrl_lognorm.shape[0] <= evaluator.cfg.max_cells
    assert evaluator._static_for(s)[0] is evaluator._static_for(s)[0]


def test_no_flow_reference_and_untrained_model_are_null(datamodule, model_config, evaluator):
    from perturb_cfm.model import PerturbCFM

    torch.manual_seed(0)
    model = PerturbCFM.from_datamodule(model_config, datamodule).eval()
    s = evaluator.summaries[0]
    req = evaluator.request(s)
    p_flow = X.PerturbCFMPredictor(model, n_count_samples=8).predict(req)
    p_none = X.PerturbCFMPredictor(model, flow=False).predict(req)
    assert np.all(p_none.delta == 0.0)
    again = X.PerturbCFMPredictor(model, n_count_samples=8).predict(req)
    assert np.array_equal(p_flow.delta, again.delta) and np.array_equal(p_flow.cells, again.cells)  # order-independent seeds
    # zero-initialised vector field => the flow is the identity => the whole shift is NB-sampling noise, which must
    # shrink like 1/sqrt(k) when more count draws are averaged (an untrained decoder has theta = 1: very noisy)
    few = X.PerturbCFMPredictor(model, n_count_samples=2).predict(req).delta
    many = X.PerturbCFMPredictor(model, n_count_samples=32).predict(req).delta
    ratio = few.std() / many.std()
    assert 2.5 < ratio < 6.0, f"shift is not pure sampling noise (std ratio {ratio:.2f}, expected ~4)"
    assert np.abs(many).mean() < 0.5 * np.abs(s.delta).mean() + 3 * np.sqrt(s.squared_error()).mean()


def test_suite_report_api(datamodule, tmp_path):
    suite = X.PerturbationBenchmarkSuite(datamodule, X.EvalConfig(max_cells=80, top_w_genes=15, n_pca=8, pca_cells=1000, tier3=False))
    report = suite.run(split="test")
    assert {"ControlMean", "TrainMean", "Additive", "GraphRidge", "NoiseCeiling(split-half)"} <= set(report.results)
    tab = report.table("pearson_w")
    assert "all" in tab.columns and tab.loc["ControlMean", "all"] == 0.0
    paired = report.paired("GraphRidge", "ControlMean", "pearson_w", n_boot=200)
    assert paired["n_perturbations"] > 0 and paired["ci_low"] <= paired["mean_diff"] <= paired["ci_high"]
    lower_better = report.paired("ControlMean", "GraphRidge", "ns_rmse", n_boot=200)  # sign flips for 'lower is better' metrics
    assert lower_better["n_perturbations"] > 0
    assert "SYNTHETIC" in report.format(("pearson_w",))
    report.save(tmp_path)
    assert any(tmp_path.glob("*_per_condition.csv")) and any(tmp_path.glob("*_summary.json"))
    assert X.metric_direction("ns_rmse_ctrl") == "min" and X.metric_direction("pds") == "max"


def test_tier1_reliability_note_flags_sparse_panels_only():
    rng = np.random.default_rng(0)
    dense, _ = make_condition(rng, g=300)  # control means 0.2 - 2.0: a healthy panel
    assert X.tier1_reliability_note([dense], tau0_sq=0.01) is None
    sparse = dataclasses.replace(dense, ctrl_mean=np.where(np.arange(300) < 250, 1e-4, 1.0))  # 83% barely expressed
    note = X.tier1_reliability_note([sparse], tau0_sq=0.01)
    assert note is not None and "NOT reliable" in note and "83%" in note
    assert X.tier1_reliability_note([dense], tau0_sq=1e-8) is not None  # a collapsed variance floor alone is also a red flag
    assert X.tier1_reliability_note([], tau0_sq=None) is None


def test_evaluator_exposes_tier1_warning_in_meta(evaluator, control_result):
    assert "tier1_warning" in control_result.meta
    assert control_result.meta["tier1_warning"] is None  # the synthetic panel is dense
