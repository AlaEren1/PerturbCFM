"""Repository-level guarantees: the documented smoke config is valid, and the notebooks stay clean and decoupled from training."""

from __future__ import annotations

import re
from pathlib import Path

import nbformat
import pytest

from perturb_cfm import utils as U

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))

# constructs that would mean training logic has leaked into a notebook (a PCA ``.fit`` for plotting is fine)
FORBIDDEN = re.compile(
    r"\.backward\(|zero_grad|\bAdamW\b|optim\.|train_vae|train_flow|PerturbCFMTrainer|flow_loss|vae_loss|class\s+\w+\(nn\.Module\)|def\s+train"
)


def test_smoke_config_is_valid_and_small():
    cfg = U.load_config(ROOT / "configs" / "smoke.yaml")
    assert cfg.name == "smoke" and cfg.device == "cpu" and "synthetic" in Path(cfg.data.h5ad_path).name
    assert cfg.train.vae_steps + cfg.train.flow_steps <= 1000 and cfg.model.vae.latent_dim <= 32


def test_pilot_config_is_valid_small_and_scored_on_the_norman_split():
    pilot, norman = U.load_config(ROOT / "configs" / "pilot.yaml"), U.load_config(ROOT / "configs" / "norman.yaml")
    assert pilot.data == norman.data and pilot.seed == norman.seed  # same file, panel and split as the baselines (keep the blocks identical)
    default = U.load_config(ROOT / "configs" / "config.yaml")
    assert pilot.train.vae_steps > pilot.train.kl_warmup_steps  # the collapse check after warm-up must mean something
    assert pilot.train.vae_steps + pilot.train.flow_steps <= 2000 and pilot.model.vector_field.hidden_dim < default.model.vector_field.hidden_dim
    assert pilot.model.ode.solver in ("euler", "midpoint", "rk4")  # fixed-step: an adaptive solver on a barely trained field can run away


def test_both_notebooks_exist():
    assert {p.name for p in NOTEBOOKS} == {"01_perturbseq_eda.ipynb", "02_trajectory_viz.ipynb"}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_clean_and_has_no_training_code(path):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert code_cells
    assert not any(c.outputs for c in code_cells), "commit notebooks without outputs (synthetic plots invite misreading)"
    assert not any(c.execution_count for c in code_cells)
    for c in code_cells:
        hit = FORBIDDEN.search(c.source)
        assert hit is None, f"training-related code in a notebook cell: {hit.group(0)!r}"
    first = code_cells[0].source
    assert "pyproject.toml" in first and "os.chdir" in first, "first cell must locate the repo root (Jupyter starts in notebooks/)"


def test_gitignore_covers_generated_files():
    lines = {ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    for needed in ("*.egg-info/", ".pytest_cache/", "__pycache__/", ".ipynb_checkpoints/", "runs/", "data/", ".env"):
        assert needed in lines, needed


def test_dev_checks_never_delete_the_whole_data_directory():
    """Regression: running the dev checks once wiped a real dataset because they did rmtree(ROOT / "data")."""
    pattern = re.compile(r'rmtree\(\s*ROOT\s*/\s*"data"\s*[,)]')
    offenders = [p.name for p in (ROOT / "dev_checks").glob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert not offenders, f"these scripts delete the whole data/ folder: {offenders}"
