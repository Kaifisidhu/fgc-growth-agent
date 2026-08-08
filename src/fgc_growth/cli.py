from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .autocoder import run_autocode_cycle
from .advanced_cycle import run_advanced_cycle
from .code_lab import CodeLab, CodeProposal
from .evolution import EvolutionEngine
from .feature_evolution import SafeFeatureEvolutionEngine
from .growth_cycle import GrowthCycle
from .memory import EvidenceMemory
from .policy import CapabilityPolicy
from .researcher import Researcher
from .safe_web import SafeWebClient
from .hypothesis import propose_feature_upgrade
from .sandbox import SandboxRunner
from .frontier_autocoder import run_frontier_autocode_cycle
from .frontier_benchmark import evaluate_models
from .scientist_cycle import run_scientist_cycle
from .memory_sentry import MemorySentry
from .provenance import HashChainLedger
from .goal_frontier import evaluate_benchmark as evaluate_goal_frontier


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_components(root: Path):
    policy = CapabilityPolicy()
    memory = EvidenceMemory(root / "workspace" / "memory" / "evidence.sqlite3")
    web = SafeWebClient(policy, policy.issue_lease())
    return policy, memory, web


def cmd_research(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, web = build_components(root)
    researcher = Researcher(web, memory)
    results, errors = researcher.search_all(args.query, args.max_results)
    signals = researcher.evidence_signals(results)
    memory.add_observation("research_signals", {"query": args.query, "signals": signals, "errors": errors})
    print(json.dumps({
        "policy_digest": policy.digest(),
        "results": [r.__dict__ for r in results],
        "errors": errors,
        "signals": signals,
        "network_usage": web.usage,
        "memory": memory.corpus_stats(),
    }, indent=2))


def cmd_evolve(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, _ = build_components(root)
    engine = EvolutionEngine(root, policy, memory, seed=args.seed)
    incumbent_before = engine.load_incumbent()
    winner, history = engine.run(args.generations, args.population)
    result_path = root / "results" / "evolution_history.json"
    policy.assert_workspace_path(root, result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(history, indent=2))
    print(json.dumps({
        "before": incumbent_before.to_dict(),
        "after": winner.to_dict(),
        "accepted_changes": sum(1 for h in history if h["accepted"]),
        "attempts": len(history),
        "history": str(result_path),
        "memory": memory.corpus_stats(),
    }, indent=2))


def cmd_features(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, _ = build_components(root)
    engine = SafeFeatureEvolutionEngine(root, policy, memory, seed=args.seed)
    candidate, history = engine.run(max_new_terms=args.max_new_terms)
    path = root / "results" / "feature_evolution_history.json"
    policy.assert_workspace_path(root, path)
    path.write_text(json.dumps(history, indent=2))
    print(json.dumps({
        "feature_candidate": candidate.to_dict(),
        "accepted_safe_features": sum(1 for x in history if x["accepted"]),
        "history": str(path),
        "automatic_safe_feature_commit": policy.allow_automatic_safe_feature_commit,
        "memory": memory.corpus_stats(),
    }, indent=2))


def cmd_cycle(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, _ = build_components(root)
    cycle = GrowthCycle(root, policy, memory, seed=args.seed)
    result = cycle.run(
        research_queries=args.research_queries,
        max_results_per_source=args.max_results,
        generations=args.generations,
        population=args.population,
        max_new_features=args.max_new_features,
        offline=args.offline,
    )
    print(json.dumps(result, indent=2))


def cmd_propose(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, _ = build_components(root)
    path = propose_feature_upgrade(root, policy, memory)
    print(json.dumps({
        "proposal": str(path),
        "automatic_candidate_code_commit": policy.allow_automatic_candidate_code_commit,
        "automatic_canary_promotion": policy.allow_automatic_canary_promotion,
        "automatic_stable_merge": policy.allow_automatic_stable_merge,
        "memory": memory.corpus_stats(),
    }, indent=2))


def _lab(root: Path, args) -> CodeLab:
    policy = CapabilityPolicy()
    return CodeLab(
        root, policy, backend=args.backend,
        allow_local_test_backend=getattr(args, "allow_local_test_backend", False),
    )


def cmd_lab_init(args) -> None:
    root = Path(args.root).resolve()
    print(json.dumps(_lab(root, args).initialize(reset=args.reset), indent=2))


def cmd_lab_status(args) -> None:
    root = Path(args.root).resolve()
    print(json.dumps(_lab(root, args).status(), indent=2))


def cmd_lab_exec(args) -> None:
    root = Path(args.root).resolve()
    result = _lab(root, args).run_shell(args.script)
    print(json.dumps(asdict(result), indent=2))
    if not result.ok:
        raise SystemExit(result.returncode or 1)


def cmd_lab_proposal(args) -> None:
    root = Path(args.root).resolve()
    proposal = CodeProposal.from_json(Path(args.proposal))
    result = _lab(root, args).run_proposal(proposal)
    print(json.dumps(asdict(result), indent=2))
    if not result.tests_passed:
        raise SystemExit(1)


def cmd_autocode(args) -> None:
    root = Path(args.root).resolve()
    policy = CapabilityPolicy()
    result = run_autocode_cycle(
        root=root,
        policy=policy,
        backend=args.backend,
        allow_local_test_backend=args.allow_local_test_backend,
        seed=args.seed,
        iterations=args.iterations,
    )
    print(json.dumps(result, indent=2))
    if not result["experiment"]["auto_promoted"]:
        raise SystemExit(2)



def cmd_advanced_cycle(args) -> None:
    root = Path(args.root).resolve()
    policy = CapabilityPolicy()
    result = run_advanced_cycle(
        root=root,
        policy=policy,
        backend=args.backend,
        allow_local_test_backend=args.allow_local_test_backend,
        seed=args.seed,
        offline=args.offline,
        code_rounds=args.code_rounds,
    )
    print(json.dumps(result, indent=2))




def cmd_canary_promote(args) -> None:
    import pandas as pd
    root = Path(args.root).resolve()
    frame = pd.read_csv(args.csv)
    if args.column not in frame.columns:
        raise SystemExit(f"missing column: {args.column}")
    result = _lab(root, args).promote_candidate_to_canary(
        frame[args.column].to_numpy(), seed=args.seed,
        minimum_lower_bound=args.minimum_lower_bound,
        worst_decile_tolerance=args.worst_decile_tolerance,
    )
    print(json.dumps(result, indent=2))
    if not result["promoted"]:
        raise SystemExit(2)

def cmd_frontier_benchmark(args) -> None:
    result = evaluate_models(seed=args.seed, members=args.members)
    print(json.dumps({k: v for k, v in result.items() if k != "model"}, indent=2))


def cmd_frontier_autocode(args) -> None:
    root = Path(args.root).resolve()
    policy = CapabilityPolicy()
    result = run_frontier_autocode_cycle(
        root=root, policy=policy, backend=args.backend,
        allow_local_test_backend=args.allow_local_test_backend,
        seed=args.seed, members=args.members,
    )
    print(json.dumps(result, indent=2))
    if not result["experiment"]["auto_promoted"]:
        raise SystemExit(2)


def cmd_scientist_cycle(args) -> None:
    root = Path(args.root).resolve()
    policy = CapabilityPolicy()
    result = run_scientist_cycle(
        root=root, policy=policy, backend=args.backend,
        allow_local_test_backend=args.allow_local_test_backend,
        seed=args.seed, offline=args.offline,
    )
    print(json.dumps(result, indent=2))


def cmd_memory_sentry_status(args) -> None:
    root = Path(args.root).resolve()
    sentry = MemorySentry(root / "workspace" / "memory" / "sentry.json")
    print(json.dumps(sentry.quarantine_stats(), indent=2))


def cmd_provenance_verify(args) -> None:
    root = Path(args.root).resolve()
    ledger = HashChainLedger(root / "workspace" / "provenance" / "growth_ledger.jsonl")
    ok, message = ledger.verify()
    print(json.dumps({"valid": ok, "message": message, "entries": len(ledger.entries())}, indent=2))
    if not ok:
        raise SystemExit(1)



def cmd_goal_frontier_benchmark(args) -> None:
    payload, frame, seed_frame, paired_gain = evaluate_goal_frontier(args.seeds, args.episodes)
    root = Path(args.root).resolve()
    output = root / "results" / "goal_frontier_v0.5.json"
    records = root / "results" / "goal_frontier_records_v0.5.csv"
    per_seed = root / "results" / "goal_frontier_per_seed_v0.5.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    frame.to_csv(records, index=False)
    seed_frame.to_csv(per_seed, index=False)
    print(json.dumps({**payload, "result_path": str(output), "records_path": str(records), "per_seed_path": str(per_seed)}, indent=2))

def cmd_status(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, _ = build_components(root)
    engine = EvolutionEngine(root, policy, memory, seed=args.seed)
    genome = engine.load_incumbent()
    feature_engine = SafeFeatureEvolutionEngine(root, policy, memory, seed=args.seed)
    feature_program = feature_engine.load(tuple(genome.weights))
    print(json.dumps({
        "version": "0.5.0",
        "policy_digest": policy.digest(),
        "network_enabled": policy.network_enabled,
        "allowed_domains": sorted(policy.allowed_domains),
        "request_budget": policy.max_requests_per_cycle,
        "byte_budget": policy.max_bytes_per_cycle,
        "code_execution_enabled": policy.code_execution_enabled,
        "sandbox_backends_available": SandboxRunner.available_backends(),
        "preferred_sandbox_backends": list(policy.preferred_sandbox_backends),
        "sandbox_network_enabled": policy.sandbox_network_enabled,
        "automatic_parameter_commit": policy.allow_automatic_parameter_commit,
        "automatic_safe_feature_commit": policy.allow_automatic_safe_feature_commit,
        "automatic_candidate_code_commit": policy.allow_automatic_candidate_code_commit,
        "automatic_canary_promotion": policy.allow_automatic_canary_promotion,
        "automatic_stable_merge": policy.allow_automatic_stable_merge,
        "capability_self_expansion": policy.capability_self_expansion,
        "genome": genome.to_dict(),
        "feature_program": feature_program.to_dict(),
        "memory": memory.corpus_stats(),
    }, indent=2))


def add_lab_backend_options(parser) -> None:
    parser.add_argument("--backend", choices=("auto", "gvisor", "docker", "local-test"), default="auto")
    parser.add_argument(
        "--allow-local-test-backend", action="store_true",
        help="explicitly allow the non-isolating subprocess backend for tests only",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FGC capability-bounded growth agent")
    parser.add_argument("--root", default=str(project_root()))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("research", help="read research from allowlisted scholarly sources")
    p.add_argument("query")
    p.add_argument("--max-results", type=int, default=4)
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("evolve", help="run bounded numerical self-improvement")
    p.add_argument("--generations", type=int, default=24)
    p.add_argument("--population", type=int, default=18)
    p.add_argument("--seed", type=int, default=20260711)
    p.set_defaults(func=cmd_evolve)

    p = sub.add_parser("evolve-features", help="invent and activate safe mathematical features")
    p.add_argument("--max-new-terms", type=int, default=3)
    p.add_argument("--seed", type=int, default=20260711)
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("cycle", help="run a complete research, evolution, and proposal cycle")
    p.add_argument("--research-queries", type=int, default=3)
    p.add_argument("--max-results", type=int, default=3)
    p.add_argument("--generations", type=int, default=16)
    p.add_argument("--population", type=int, default=14)
    p.add_argument("--max-new-features", type=int, default=2)
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--offline", action="store_true")
    p.set_defaults(func=cmd_cycle)

    p = sub.add_parser("propose", help="write a core-code proposal for human review")
    p.set_defaults(func=cmd_propose)

    p = sub.add_parser("lab-init", help="initialize the isolated Git code laboratory")
    p.add_argument("--reset", action="store_true")
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_lab_init)

    p = sub.add_parser("lab-status", help="show code-lab branches and sandbox backend")
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_lab_status)

    p = sub.add_parser("lab-exec", help="run bash inside a disposable sandbox worktree")
    p.add_argument("script")
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_lab_exec)

    p = sub.add_parser("lab-proposal", help="test and candidate-promote a JSON code proposal")
    p.add_argument("proposal")
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_lab_proposal)

    p = sub.add_parser("autocode", help="invent, test, and candidate-promote a contextual router")
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--iterations", type=int, default=400)
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_autocode)

    p = sub.add_parser("advanced-cycle", help="run research, numerical, formula, and code self-improvement")
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--code-rounds", type=int, default=2)
    p.add_argument("--offline", action="store_true")
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_advanced_cycle)

    p = sub.add_parser("canary-promote", help="promote candidate to canary after paired multi-seed validation")
    p.add_argument("csv")
    p.add_argument("--column", default="frontier_meta_gain")
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--minimum-lower-bound", type=float, default=0.005)
    p.add_argument("--worst-decile-tolerance", type=float, default=-0.003)
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_canary_promote)

    p = sub.add_parser("frontier-benchmark", help="evaluate uncertainty-aware world-model routing under distribution shift")
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--members", type=int, default=13)
    p.set_defaults(func=cmd_frontier_benchmark)

    p = sub.add_parser("frontier-autocode", help="train, render, test, and candidate-promote the frontier router")
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--members", type=int, default=13)
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_frontier_autocode)

    p = sub.add_parser("scientist-cycle", help="schedule a research portfolio and run provenance-tracked growth")
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--offline", action="store_true")
    add_lab_backend_options(p)
    p.set_defaults(func=cmd_scientist_cycle)

    p = sub.add_parser("memory-sentry-status", help="show admitted and quarantined long-term memories")
    p.set_defaults(func=cmd_memory_sentry_status)

    p = sub.add_parser("provenance-verify", help="verify the hash-chained growth ledger")
    p.set_defaults(func=cmd_provenance_verify)

    p = sub.add_parser("goal-frontier-benchmark", help="evaluate adaptive feasible-goal routing under delayed goals and distribution shift")
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--episodes", type=int, default=900)
    p.set_defaults(func=cmd_goal_frontier_benchmark)

    p = sub.add_parser("status", help="show capabilities, memory, models, and lab backends")
    p.add_argument("--seed", type=int, default=20260711)
    p.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
