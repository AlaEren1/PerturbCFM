"""The memory-bounded code paths (needed for 100k-cell data) must give exactly the results of the straightforward algorithms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from perturb_cfm import dataset as D


def reference_hvg(counts: sp.csr_matrix, n_top: int, target_sum: float, forced, n_bins: int = 20) -> np.ndarray:
    """The original, memory-hungry implementation (materialises the normalised matrix and its square)."""
    n_cells, n_genes = counts.shape
    lib = np.asarray(counts.sum(axis=1)).ravel()
    norm = sp.csr_matrix(sp.diags(target_sum / np.maximum(lib, 1.0)) @ counts)
    mean = np.asarray(norm.mean(axis=0)).ravel().astype(np.float64)
    mean_sq = np.asarray(norm.multiply(norm).mean(axis=0)).ravel().astype(np.float64)
    var = np.maximum(mean_sq - mean**2, 0.0) * n_cells / max(n_cells - 1, 1)
    mean = np.where(mean == 0, 1e-12, mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = var / mean
        disp = np.where(disp == 0, np.nan, disp)
        log_disp = np.log(disp)
    frame = pd.DataFrame({"m": np.log1p(mean), "d": log_disp})
    frame["bin"] = pd.cut(frame["m"], n_bins)
    grouped = frame.groupby("bin", observed=True)["d"]
    z = ((frame["d"] - grouped.transform("mean")) / grouped.transform("std")).to_numpy()
    z = np.where(np.isfinite(z), z, -np.inf)
    top = np.argsort(-z, kind="stable")[: min(n_top, n_genes)]
    return np.array(sorted(set(top.tolist()) | set(int(i) for i in (forced or []))), dtype=np.int64)


@pytest.fixture(scope="module")
def counts() -> sp.csr_matrix:
    rng = np.random.default_rng(0)
    mu = rng.gamma(0.7, 2.0, size=300)
    lib = rng.uniform(0.5, 2.0, size=(700, 1))
    lam = rng.gamma(2.0, 1.0, size=(700, 300)) * mu * lib
    return sp.csr_matrix(rng.poisson(lam).astype(np.float32))


@pytest.mark.parametrize("chunk_rows", [1, 7, 128, 100000])
def test_chunked_hvg_equals_reference_on_a_row_subset(counts, chunk_rows):
    rows = np.sort(np.random.default_rng(1).choice(counts.shape[0], 450, replace=False))
    forced = [3, 250]
    expected = reference_hvg(counts[rows], 60, 1e4, forced)
    got = D.select_highly_variable_genes(counts, 60, 1e4, forced, rows=rows, chunk_rows=chunk_rows)
    assert np.array_equal(got, expected)
    # passing only the allowed cells (the old calling convention) still works and agrees
    assert np.array_equal(D.select_highly_variable_genes(counts[rows], 60, 1e4, forced, chunk_rows=chunk_rows), expected)


def test_hvg_never_looks_at_rows_outside_the_allowed_set(counts):
    rows = np.arange(0, 400)
    poisoned = counts.tolil(copy=True)
    poisoned[400:, :] = 0
    poisoned = poisoned.tocsr()
    a = D.select_highly_variable_genes(counts, 50, 1e4, rows=rows)
    b = D.select_highly_variable_genes(poisoned, 50, 1e4, rows=rows)
    assert np.array_equal(a, b), "cells outside `rows` influenced the HVG choice (leak)"
    with pytest.raises(ValueError, match="no cells"):
        D.select_highly_variable_genes(counts, 50, 1e4, rows=np.array([], dtype=np.int64))


@pytest.mark.parametrize("chunk", [3, 1 << 24])
def test_raw_count_gate_messages_do_not_depend_on_chunking(monkeypatch, chunk):
    monkeypatch.setattr(D, "_VALIDATE_CHUNK", chunk)
    good = sp.csr_matrix(np.arange(40, dtype=np.float32).reshape(5, 8))
    assert D.validate_raw_counts(good).nnz == good.nnz

    bad = good.copy()
    bad.data[[2, 9, 30]] += 0.5  # 3 non-integer entries
    with pytest.raises(D.RawCountsError, match=r"7[3.5, 10.5, 31.5]7% of non-zero entries are non-integer \(e\.g\. \[3\.5, 10\.5, 31\.5\]\)"):
        D.validate_raw_counts(bad, "x")

    negative = good.copy()
    negative.data[5] = -4.0
    with pytest.raises(D.RawCountsError, match=r"negative values \(min=-4\)"):
        D.validate_raw_counts(negative)

    nan = good.copy()
    nan.data[20] = np.nan
    with pytest.raises(D.RawCountsError, match="NaN/inf"):
        D.validate_raw_counts(nan)

    with pytest.raises(D.RawCountsError, match="no non-zero entries"):
        D.validate_raw_counts(sp.csr_matrix((3, 3), dtype=np.float32))
