"""The minimum-expression filter of the HVG selection (`data.hvg_min_mean`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from perturb_cfm import dataset as D
from perturb_cfm import utils as U


def dense_reference(counts: np.ndarray, rows: np.ndarray, n_top: int, target_sum: float, forced, min_mean: float, n_bins: int = 20) -> np.ndarray:
    """Independent dense implementation of Seurat-style HVGs with a minimum raw-mean filter (small data only)."""
    x = counts[rows].astype(np.float64)
    lib = x.sum(axis=1, keepdims=True)
    norm = x * target_sum / np.maximum(lib, 1.0)
    mean = norm.mean(axis=0)
    var = norm.var(axis=0, ddof=1)
    eligible = x.mean(axis=0) >= min_mean
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = np.where(var > 0, var / np.where(mean == 0, 1e-12, mean), np.nan)
    frame = pd.DataFrame({"m": np.log1p(np.where(mean == 0, 1e-12, mean)), "d": np.log(disp)}).iloc[np.flatnonzero(eligible)].copy()
    frame["bin"] = pd.cut(frame["m"], n_bins)
    grouped = frame.groupby("bin", observed=True)["d"]
    z_sub = ((frame["d"] - grouped.transform("mean")) / grouped.transform("std")).to_numpy()
    z = np.full(counts.shape[1], -np.inf)
    z[np.flatnonzero(eligible)] = np.where(np.isfinite(z_sub), z_sub, -np.inf)
    top = np.argsort(-z, kind="stable")[: min(n_top, counts.shape[1])]
    top = top[eligible[top]]
    return np.array(sorted(set(top.tolist()) | set(int(i) for i in (forced or []))), dtype=np.int64)


@pytest.fixture(scope="module")
def counts() -> np.ndarray:
    rng = np.random.default_rng(3)
    mu = np.concatenate([rng.gamma(0.7, 2.0, size=200), rng.gamma(0.5, 0.01, size=200)])  # 200 expressed genes + 200 barely expressed ones
    lib = rng.uniform(0.6, 1.6, size=(800, 1))
    lam = rng.gamma(1.5, 1.0, size=(800, 400)) * mu * lib
    return rng.poisson(lam).astype(np.float32)


def test_filter_matches_an_independent_dense_reference(counts):
    rows = np.sort(np.random.default_rng(0).choice(800, 500, replace=False))
    for min_mean in (0.05, 0.3, 1.0):
        expected = dense_reference(counts, rows, 60, 1e4, [5, 390], min_mean)
        got = D.select_highly_variable_genes(sp.csr_matrix(counts), 60, 1e4, [5, 390], rows=rows, min_mean=min_mean, chunk_rows=97)
        assert np.array_equal(got, expected), min_mean


def test_selected_genes_are_expressed_except_forced_targets(counts):
    rows = np.arange(0, 600)
    raw_mean = counts[rows].mean(axis=0)
    forced = [int(np.argmin(raw_mean))]  # the rarest gene is a perturbation target: it must stay
    got = D.select_highly_variable_genes(sp.csr_matrix(counts), 80, 1e4, forced, rows=rows, min_mean=0.2)
    assert forced[0] in got
    others = np.setdiff1d(got, forced)
    assert (raw_mean[others] >= 0.2).all(), "an under-expressed gene entered the ranking"
    # without the filter the same call does pick barely-expressed genes (this is what the filter prevents)
    unfiltered = D.select_highly_variable_genes(sp.csr_matrix(counts), 80, 1e4, forced, rows=rows)
    assert (raw_mean[np.setdiff1d(unfiltered, forced)] < 0.2).any()


def test_a_shortfall_is_never_filled_with_under_expressed_genes(counts, caplog):
    rows = np.arange(0, 600)
    raw_mean = counts[rows].mean(axis=0)
    eligible = np.flatnonzero(raw_mean >= 0.5)
    with caplog.at_level("WARNING"):
        got = D.select_highly_variable_genes(sp.csr_matrix(counts), 399, 1e4, rows=rows, min_mean=0.5)
    assert set(got.tolist()) <= set(eligible.tolist()) and got.size < 399
    assert any("smaller than requested" in r.message for r in caplog.records)


def test_eligibility_uses_only_the_allowed_cells(counts):
    rows = np.arange(0, 400)
    poisoned = counts.copy()
    poisoned[400:, 250:] = 500.0  # huge counts for rare genes, in cells that must not be looked at
    a = D.select_highly_variable_genes(sp.csr_matrix(counts), 50, 1e4, rows=rows, min_mean=0.1)
    b = D.select_highly_variable_genes(sp.csr_matrix(poisoned), 50, 1e4, rows=rows, min_mean=0.1)
    assert np.array_equal(a, b), "cells outside `rows` changed the expression filter (leak)"


def test_min_mean_zero_is_identical_to_no_filter(counts):
    rows = np.arange(0, 700)
    a = D.select_highly_variable_genes(sp.csr_matrix(counts), 70, 1e4, [2], rows=rows)
    b = D.select_highly_variable_genes(sp.csr_matrix(counts), 70, 1e4, [2], rows=rows, min_mean=0.0)
    assert np.array_equal(a, b)


def test_config_validates_hvg_min_mean():
    assert U.DataConfig(hvg_min_mean=0.05).hvg_min_mean == 0.05
    with pytest.raises(U.ConfigError, match="hvg_min_mean"):
        U.DataConfig(hvg_min_mean=-0.1)
