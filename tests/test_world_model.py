import numpy as np

from fgc_growth.world_model import BootstrapRouterEnsemble


def _data(n=120):
    rng = np.random.default_rng(7)
    contexts = []
    labels = []
    for _ in range(n):
        c = {
            "risk": float(rng.random()),
            "goal_entropy": float(rng.random()),
            "model_entropy": float(rng.random()),
            "nuisance": float(rng.random()),
        }
        contexts.append(c)
        labels.append(c["risk"] * c["model_entropy"] + 0.2 * c["goal_entropy"] > 0.35)
    return contexts, np.asarray(labels, dtype=float)


def test_ensemble_round_trip_and_bounded_routing():
    contexts, labels = _data()
    model = BootstrapRouterEnsemble.fit(contexts, labels, seed=3, members=5, epochs=80)
    restored = BootstrapRouterEnsemble.from_dict(model.to_dict())
    for context in contexts[:5]:
        assert 0.0 <= restored.route(context) <= 1.0
        report = restored.diagnose(context)
        assert report.epistemic_std >= 0.0
        assert report.conservative_probability >= report.probability


def test_ensemble_learns_nontrivial_signal():
    contexts, labels = _data()
    model = BootstrapRouterEnsemble.fit(contexts, labels, seed=4, members=5, epochs=120)
    assert model.brier_score(contexts, labels) < 0.24
