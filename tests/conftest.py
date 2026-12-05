"""Shared fixtures. All data lives in pytest's tmp dirs (never in the project tree) and is SYNTHETIC."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from perturb_cfm import dataset as D
from perturb_cfm import utils as U

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def small_setup(tmp_path_factory):
    """(datamodule, ModelConfig) on a small synthetic Perturb-seq set: ~125 genes, 2 contexts, ~100 perturbations."""
    work = tmp_path_factory.mktemp("synthetic_data")
    cfg = U.load_config(ROOT / "configs" / "config.yaml")
    d = copy.deepcopy(cfg.data)
    d.h5ad_path = str(work / "tests_synthetic.h5ad")
    d.graph.go_annotations_path = str(work / "go.tsv")
    d.graph.string_links_path = str(work / "links.txt")
    d.graph.string_info_path = str(work / "info.tsv")
    d.n_top_genes = 120
    d.synthetic.n_genes = 300
    d.synthetic.n_single_perts, d.synthetic.n_combo_perts = 24, 24
    d.synthetic.n_control_cells_per_context = 600
    d.synthetic.cells_per_pert_min, d.synthetic.cells_per_pert_max = 40, 70
    d.loader.perts_per_batch, d.loader.cells_per_pert = 8, 16
    dm = D.PerturbSeqDataModule(d, seed=5).setup()
    mcfg = copy.deepcopy(cfg.model)
    mcfg.vae.latent_dim, mcfg.vae.hidden_dims = 16, [128, 64]
    mcfg.perturb_encoder.hidden_dim, mcfg.perturb_encoder.learnable_node_dim = 32, 8
    mcfg.vector_field.hidden_dim, mcfg.vector_field.depth, mcfg.vector_field.time_embed_dim = 64, 3, 32
    return dm, mcfg


@pytest.fixture(scope="session")
def datamodule(small_setup):
    return small_setup[0]


@pytest.fixture(scope="session")
def model_config(small_setup):
    return small_setup[1]
