"""The seven frozen contracts. Change only through an Accepted DECISIONS.md entry."""
from __future__ import annotations

import importlib

from .episode import Episode, load_episodes, save_episodes
from .estimated_utility import EstimatedUtility
from .feedback import FeedbackLog
from .memory import Memory, MemorySet, Query
from .metrics import METRIC_NAMES, MetricsRecord, load_records, save_records
from .oracle import OracleUtility
from .retriever import Ranking, Retriever

__all__ = [
    "Episode", "save_episodes", "load_episodes",
    "Memory", "Query", "MemorySet",
    "OracleUtility",
    "Ranking", "Retriever",
    "FeedbackLog",
    "EstimatedUtility",
    "MetricsRecord", "METRIC_NAMES", "save_records", "load_records",
    "load_component", "load_components",
]


def load_component(path: str):
    """Import 'package.module:attribute', e.g. 'stubs.retriever_random:RandomRetriever'.

    Swapping a stub for the real component = changing one line in
    experiments/components.yaml; the code that uses it does not change.
    """
    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr)


def load_components(yaml_path: str = "experiments/components.yaml") -> dict:
    import yaml
    with open(yaml_path) as f:
        spec = yaml.safe_load(f)
    return {role: load_component(p) for role, p in spec.items()}
