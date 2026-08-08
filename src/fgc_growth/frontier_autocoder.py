"""Autonomous generation of an uncertainty-aware contextual router plugin."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import textwrap

from .code_lab import CodeLab, CodeProposal, ExperimentResult
from .frontier_benchmark import train_frontier_model
from .policy import CapabilityPolicy


def _render_array(value) -> str:
    return repr([[float(x) for x in row] for row in value]) if getattr(value, "ndim", 1) == 2 else repr([float(x) for x in value])


def _render_router(model) -> str:
    payload = model.to_dict()
    weights = repr(payload["weights"])
    mean = repr(payload["feature_mean"])
    scale = repr(payload["feature_scale"])
    robustness_bias = float(payload["robustness_bias"])
    abstention_std = float(payload["abstention_std"])
    return textwrap.dedent(f'''\
        """Autonomously learned uncertainty-aware FGC frontier router.

        The plugin is a frozen bootstrap ensemble. It has no file, shell, or network
        access. High ensemble disagreement does not create evidence; it invokes a
        bounded conservative bias toward preserving robust feasible goals.
        """
        from __future__ import annotations
        import math
        import numpy as np

        WEIGHTS = np.asarray({weights}, dtype=float)
        FEATURE_MEAN = np.asarray({mean}, dtype=float)
        FEATURE_SCALE = np.asarray({scale}, dtype=float)
        ROBUSTNESS_BIAS = {robustness_bias!r}
        ABSTENTION_STD = {abstention_std!r}

        def _features(context: dict[str, float]) -> np.ndarray:
            keys = ("risk", "goal_entropy", "model_entropy", "nuisance")
            v = np.clip(np.asarray([float(context[k]) for k in keys]), 0.0, 1.0)
            features = [1.0, *v.tolist(), *(v * v).tolist()]
            for i in range(len(v)):
                for j in range(i + 1, len(v)):
                    features.append(float(v[i] * v[j]))
            features.append(float(v[0] ** 3))
            x = np.asarray(features, dtype=float)
            x[1:] = (x[1:] - FEATURE_MEAN) / FEATURE_SCALE
            return x

        def _member_probabilities(context: dict[str, float]) -> np.ndarray:
            z = np.clip(WEIGHTS @ _features(context), -30.0, 30.0)
            return 1.0 / (1.0 + np.exp(-z))

        def predict_probability(context: dict[str, float]) -> float:
            return float(_member_probabilities(context).mean())

        def diagnostics(context: dict[str, float]) -> dict[str, float | bool]:
            probabilities = _member_probabilities(context)
            probability = float(probabilities.mean())
            uncertainty = float(probabilities.std())
            risk = float(np.clip(context["risk"], 0.0, 1.0))
            conservative = float(np.clip(
                probability + ROBUSTNESS_BIAS * uncertainty * (0.30 + 0.70 * risk),
                0.0, 1.0,
            ))
            return {{
                "probability": probability,
                "epistemic_std": uncertainty,
                "conservative_probability": conservative,
                "abstained": uncertainty >= ABSTENTION_STD,
            }}

        def route(context: dict[str, float]) -> float:
            return float(diagnostics(context)["conservative_probability"])
    ''')


def _render_test() -> str:
    return textwrap.dedent('''\
        from fgc_growth.experimental.frontier_router import diagnostics, route

        CONTEXT = {"risk": 0.7, "goal_entropy": 0.5, "model_entropy": 0.6, "nuisance": 0.3}

        def test_frontier_router_is_bounded_and_reports_uncertainty():
            value = route(CONTEXT)
            report = diagnostics(CONTEXT)
            assert 0.0 <= value <= 1.0
            assert 0.0 <= report["probability"] <= 1.0
            assert report["epistemic_std"] >= 0.0
            assert isinstance(report["abstained"], bool)

        def test_high_risk_uncertainty_never_reduces_robust_mixture():
            report = diagnostics({"risk": 1.0, "goal_entropy": 0.9, "model_entropy": 0.9, "nuisance": 0.9})
            assert report["conservative_probability"] >= report["probability"]
    ''')


def build_frontier_proposal(seed: int = 20260711, members: int = 13) -> tuple[CodeProposal, dict]:
    model = train_frontier_model(seed=seed, members=members)
    proposal = CodeProposal(
        name="uncertainty-aware-frontier-router",
        rationale=(
            "Replace a single linear contextual gate with a calibrated bootstrap "
            "world-model ensemble, nonlinear context features, uncertainty diagnostics, "
            "and bounded conservative routing under risk."
        ),
        files={
            "src/fgc_growth/experimental/frontier_router.py": _render_router(model),
            "tests/experimental/test_frontier_router.py": _render_test(),
        },
        commands=(
            "python -m pytest -q",
            "python -m benchmarks.experimental.frontier_router_benchmark --min-gain 0.006 --min-worst-suite-gain -0.002",
        ),
        promotion_metric="frontier_meta_gain",
        minimum_metric=0.006,
        minimum_improvement=0.00005,
    )
    return proposal, {"model": model.to_dict(), "members": members}


def run_frontier_autocode_cycle(
    root: Path,
    policy: CapabilityPolicy,
    backend: str = "auto",
    allow_local_test_backend: bool = False,
    seed: int = 20260711,
    members: int = 13,
) -> dict:
    proposal, training = build_frontier_proposal(seed, members)
    lab = CodeLab(root, policy, backend, allow_local_test_backend)
    result: ExperimentResult = lab.run_proposal(proposal)
    payload = {
        "training": training,
        "proposal": asdict(proposal),
        "experiment": asdict(result),
        "policy_digest": policy.digest(),
        "stable_merge_performed": False,
    }
    output = root / "results" / "latest_frontier_autocode_cycle.json"
    policy.assert_workspace_path(root, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    payload["result_path"] = str(output)
    return payload
