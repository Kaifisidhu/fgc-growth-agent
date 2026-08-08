from __future__ import annotations
import argparse
import json
from pathlib import Path

from .evolution import EvolutionEngine
from .memory import EvidenceMemory
from .policy import CapabilityPolicy
from .researcher import Researcher
from .safe_web import SafeWebClient
from .hypothesis import propose_feature_upgrade


def project_root() -> Path:
    # Installed package lives under ROOT/src/fgc_growth.
    return Path(__file__).resolve().parents[2]


def build_components(root: Path):
    policy = CapabilityPolicy()
    memory = EvidenceMemory(root / "workspace" / "memory" / "evidence.sqlite3")
    web = SafeWebClient(policy)
    return policy, memory, web


def cmd_research(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, web = build_components(root)
    researcher = Researcher(web, memory)
    results = researcher.search_arxiv(args.query, args.max_results)
    signals = researcher.evidence_signals(results)
    memory.add_observation("research_signals", {"query": args.query, "signals": signals})
    print(json.dumps({
        "policy_digest": policy.digest(),
        "results": [r.__dict__ for r in results],
        "signals": signals,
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



def cmd_propose(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, _ = build_components(root)
    path = propose_feature_upgrade(root, policy, memory)
    print(json.dumps({
        "proposal": str(path),
        "automatic_code_commit": policy.allow_automatic_code_commit,
        "human_review_required": policy.require_human_approval_for_code,
        "memory": memory.corpus_stats(),
    }, indent=2))


def cmd_status(args) -> None:
    root = Path(args.root).resolve()
    policy, memory, _ = build_components(root)
    engine = EvolutionEngine(root, policy, memory, seed=args.seed)
    genome = engine.load_incumbent()
    print(json.dumps({
        "version": "0.1.0",
        "policy_digest": policy.digest(),
        "network_enabled": policy.network_enabled,
        "allowed_domains": sorted(policy.allowed_domains),
        "automatic_parameter_commit": policy.allow_automatic_parameter_commit,
        "automatic_code_commit": policy.allow_automatic_code_commit,
        "genome": genome.to_dict(),
        "memory": memory.corpus_stats(),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="FGC capability-bounded growth agent")
    parser.add_argument("--root", default=str(project_root()))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("research", help="read research from allowlisted sources")
    p.add_argument("query")
    p.add_argument("--max-results", type=int, default=5)
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("evolve", help="run bounded numerical self-improvement")
    p.add_argument("--generations", type=int, default=24)
    p.add_argument("--population", type=int, default=18)
    p.add_argument("--seed", type=int, default=20260711)
    p.set_defaults(func=cmd_evolve)

    p = sub.add_parser("propose", help="write a human-reviewed structural code proposal")
    p.set_defaults(func=cmd_propose)

    p = sub.add_parser("status", help="show capabilities, memory, and current genome")
    p.add_argument("--seed", type=int, default=20260711)
    p.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
