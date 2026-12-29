"""Templates package with lazy exports to avoid eager heavy imports."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # data
    "PATH": (".data", "PATH"),
    "DOWNLOAD_PATH": (".data", "DOWNLOAD_PATH"),
    "BED_PATH": (".data", "BED_PATH"),
    "CHROMOSOMES": (".data", "CHROMOSOMES"),
    "BED_FILES": (".data", "BED_FILES"),
    "CHROMOSOME_SOURCE": (".data", "CHROMOSOME_SOURCE"),
    "get_all_chromosomes": (".data", "get_all_chromosomes"),
    "decompress_chromosome": (".data", "decompress_chromosome"),
    "read_bed_file": (".data", "read_bed_file"),
    # enformer dataset
    "ShardedChromatinDataset": (".enformer_dataset", "ShardedChromatinDataset"),
    "MultiCellTypeChromatinDataset": (".enformer_dataset", "MultiCellTypeChromatinDataset"),
    # enformer trainer
    "EnformerForSequenceClassification": (".enformer_trainer", "EnformerForSequenceClassification"),
    "EnformerTrainer": (".enformer_trainer", "EnformerTrainer"),
    "load_enformer_checkpoint": (".enformer_trainer", "load_enformer_checkpoint"),
    # multitask (shared trunk, per-cell-type heads)
    "EnformerMultiCellType": (".enformer_multitask", "EnformerMultiCellType"),
    "MultiTaskEnformerTrainer": (".enformer_multitask", "MultiTaskEnformerTrainer"),
    "load_split_checkpoint": (".enformer_multitask", "load_split_checkpoint"),
    # genentech model
    "GenentechEnformerForSequenceClassification": (
        ".genentech_model",
        "GenentechEnformerForSequenceClassification",
    ),
    "GenentechGReluForSequenceClassification": (
        ".genentech_model",
        "GenentechGReluForSequenceClassification",
    ),
    "save_checkpoint_loading_report": (".genentech_model", "save_checkpoint_loading_report"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
