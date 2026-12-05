"""PerturbCFM: prior-graph-conditioned minibatch OT flow matching for Perturb-seq.

Public API surface. ``utils`` and ``dataset`` are imported eagerly; the neural modules in ``model`` and the
evaluation modules (``baselines``, ``metrics``) are resolved lazily (PEP 562) so that DataLoader worker
processes, which re-import this package under Windows ``spawn``, do not pay for PyTorch Geometric,
torchdiffeq, POT or scikit-learn.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, List

from ._version import __version__
from .dataset import (
    SPLIT_NAMES,
    CellStore,
    ContextStratifiedSampler,
    FlowBatchCollator,
    GenePriorGraphBuilder,
    PerturbationParser,
    PerturbationTable,
    PerturbSeqDataModule,
    PerturbSeqDataset,
    PerturbSplitManager,
    PriorGraph,
    RawCountsError,
    SplitResult,
    make_synthetic_perturbseq,
    validate_raw_counts,
)
from .utils import (
    EMA,
    CheckpointManager,
    ConfigError,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    count_parameters,
    get_device,
    get_logger,
    load_config,
    seed_everything,
)

if TYPE_CHECKING:  # pragma: no cover - static analysis only
    from .model import (
        AdaLNZeroBlock,
        AdaLNZeroVectorField,
        EpistaticGATv2Encoder,
        MinibatchOTSolver,
        NBManifoldVAE,
        PerturbCFM,
    )

_LAZY_SOURCES = {
    **{name: ".model" for name in ("NBManifoldVAE", "EpistaticGATv2Encoder", "AdaLNZeroBlock", "AdaLNZeroVectorField", "MinibatchOTSolver", "PerturbCFM")},
    **{name: ".baselines" for name in ("ControlMeanBaseline", "TrainMeanBaseline", "AdditiveGeneBaseline", "GraphRidgeBaseline", "BasePerturbationBaseline")},
    **{name: ".metrics" for name in ("EvalConfig", "PerturbationEvaluator", "PerturbationBenchmarkSuite", "PerturbCFMPredictor", "PseudobulkNoiseScaler", "PIEEvaluator", "OptimalTransportMetrics")},
}
_LAZY_MODEL_NAMES = tuple(_LAZY_SOURCES)

__all__ = [
    "__version__",
    # utils
    "ConfigError",
    "ExperimentConfig",
    "ModelConfig",
    "TrainConfig",
    "load_config",
    "seed_everything",
    "get_device",
    "get_logger",
    "count_parameters",
    "EMA",
    "CheckpointManager",
    # dataset
    "SPLIT_NAMES",
    "RawCountsError",
    "validate_raw_counts",
    "PerturbationParser",
    "PriorGraph",
    "GenePriorGraphBuilder",
    "SplitResult",
    "PerturbSplitManager",
    "PerturbationTable",
    "CellStore",
    "PerturbSeqDataset",
    "ContextStratifiedSampler",
    "FlowBatchCollator",
    "PerturbSeqDataModule",
    "make_synthetic_perturbseq",
    # model, baselines, metrics (lazy)
    *_LAZY_MODEL_NAMES,
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SOURCES:
        module = importlib.import_module(_LAZY_SOURCES[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_LAZY_MODEL_NAMES))
