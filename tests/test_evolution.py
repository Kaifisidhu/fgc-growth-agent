from pathlib import Path
import numpy as np
from fgc_growth.benchmark import evaluate_genome, generate_scenarios
from fgc_growth.evolution import CandidateGenome, EvolutionEngine
from fgc_growth.memory import EvidenceMemory
from fgc_growth.policy import CapabilityPolicy


def test_benchmark_is_deterministic():
    s = generate_scenarios(7, 8, (2, 8, 32))
    w = np.array([0.2, 0.3, 0.2, 0.1, 0.0, -0.1])
    assert evaluate_genome(w, s) == evaluate_genome(w, s)


def test_short_evolution_does_not_expand_capabilities(tmp_path: Path):
    (tmp_path / "workspace" / "memory").mkdir(parents=True)
    (tmp_path / "workspace" / "proposals").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    policy = CapabilityPolicy()
    before = policy.digest()
    memory = EvidenceMemory(tmp_path / "workspace" / "memory" / "evidence.sqlite3")
    engine = EvolutionEngine(tmp_path, policy, memory, seed=9)
    winner, history = engine.run(generations=2, population=4)
    assert policy.digest() == before
    assert len(winner.weights) == 6
    assert (tmp_path / "workspace" / "candidate_genome.json").exists()
