"""Bounded autonomous coder for the contextual-router research gap.

The governor searches numerical router parameters, renders them as readable
Python source, and submits that source to the disposable code lab. Future coder
strategies can be added without making candidate code part of the governor.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import textwrap

from .router_benchmark import optimize_coefficients

from .code_lab import CodeLab, CodeProposal, ExperimentResult
from .policy import CapabilityPolicy


def _render_router(coefficients) -> str:
    values = ", ".join(f"{float(x):.12g}" for x in coefficients)
    return textwrap.dedent(f'''\
        """Sandbox-evolved contextual router.

        This plugin is automatically promotable only to the isolated candidate
        branch. It maps observable task context to a mixture of two goal-capacity
        experts. No I/O or network access is required at inference time.
        """
        from __future__ import annotations
        import math

        COEFFICIENTS = ({values})

        def route(context: dict[str, float]) -> float:
            features = (
                1.0,
                float(context["risk"]),
                float(context["goal_entropy"]),
                float(context["model_entropy"]),
                float(context["nuisance"]),
            )
            z = sum(w * x for w, x in zip(COEFFICIENTS, features))
            z = max(-20.0, min(20.0, z))
            return 1.0 / (1.0 + math.exp(-z))
    ''')


def _render_test() -> str:
    return textwrap.dedent('''\
        from fgc_growth.experimental.contextual_router import route

        def test_router_is_bounded_and_context_sensitive():
            low = route({"risk": 0.1, "goal_entropy": 0.2, "model_entropy": 0.2, "nuisance": 0.9})
            high = route({"risk": 0.9, "goal_entropy": 0.9, "model_entropy": 0.9, "nuisance": 0.1})
            assert 0.0 <= low <= 1.0
            assert 0.0 <= high <= 1.0
            assert abs(high - low) > 0.05
    ''')


def build_router_proposal(seed: int = 20260711, iterations: int = 400) -> tuple[CodeProposal, dict]:
    coefficients, training_metrics = optimize_coefficients(seed=seed, iterations=iterations)
    proposal = CodeProposal(
        name="contextual-goal-capacity-router",
        rationale=(
            "Replace a globally fixed feature trade-off with a context-dependent "
            "mixture of standard and robust goal-capacity experts."
        ),
        files={
            "src/fgc_growth/experimental/contextual_router.py": _render_router(coefficients),
            "tests/experimental/test_contextual_router.py": _render_test(),
        },
        commands=(
            "python -m pytest -q",
            "python -m benchmarks.experimental.contextual_router_benchmark --min-gain 0.002",
        ),
        promotion_metric="holdout_score_gain",
        minimum_metric=0.002,
        minimum_improvement=0.00005,
    )
    return proposal, {
        "coefficients": [float(x) for x in coefficients],
        "training_metrics": training_metrics.to_dict(),
    }


def run_autocode_cycle(
    root: Path,
    policy: CapabilityPolicy,
    backend: str = "auto",
    allow_local_test_backend: bool = False,
    seed: int = 20260711,
    iterations: int = 400,
) -> dict:
    proposal, search = build_router_proposal(seed, iterations)
    lab = CodeLab(root, policy, backend, allow_local_test_backend)
    result: ExperimentResult = lab.run_proposal(proposal)
    payload = {
        "search": search,
        "proposal": asdict(proposal),
        "experiment": asdict(result),
        "policy_digest": policy.digest(),
        "stable_merge_performed": False,
    }
    output = root / "results" / "latest_autocode_cycle.json"
    policy.assert_workspace_path(root, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    payload["result_path"] = str(output)
    return payload
