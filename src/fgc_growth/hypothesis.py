"""Generate human-reviewed structural hypotheses from benchmark failures."""
from __future__ import annotations
import json
from pathlib import Path

from .memory import EvidenceMemory
from .patch_guard import write_review_proposal
from .policy import CapabilityPolicy


def propose_feature_upgrade(root: Path, policy: CapabilityPolicy, memory: EvidenceMemory) -> Path:
    history_path = root / "results" / "evolution_history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text())
        rejected = [x for x in history if not x.get("accepted")]
        last_reason = rejected[-1]["reason"] if rejected else "no rejected candidate available"
    else:
        last_reason = "no benchmark history available"

    # The agent proposes a bounded representational extension, not a permission
    # change. This file is never imported automatically.
    source = f'''"""Candidate nonlinear feature map proposed from benchmark diagnosis.

Diagnosis from the latest lineage: {last_reason}

This proposal adds interactions between robust capacity, threshold capacity,
and cost. It contains no I/O, network, process, or filesystem capability.
"""
from __future__ import annotations
import numpy as np


def transform_features(base: np.ndarray) -> np.ndarray:
    """Map [fgc, rfgc, entropic, threshold, support, cost] to richer features."""
    x = np.asarray(base, dtype=float)
    if x.shape[-1] != 6:
        raise ValueError("expected six base features")
    fgc, rfgc, entropic, threshold, support, cost = np.moveaxis(x, -1, 0)
    extra = np.stack([
        rfgc * threshold,
        fgc * rfgc,
        rfgc / (1.0 + np.maximum(cost, 0.0)),
        threshold / (1.0 + np.maximum(cost, 0.0)),
        support * (1.0 - rfgc),
    ], axis=-1)
    return np.concatenate([x, extra], axis=-1)
'''
    path = write_review_proposal(root, "nonlinear_goal_features", source, policy)
    memory.add_observation(
        "structural_code_proposal",
        {
            "path": str(path),
            "diagnosis": last_reason,
            "automatic_commit": False,
        },
    )
    return path
