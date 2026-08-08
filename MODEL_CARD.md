# Model card — FGC Growth Agent v0.5

## Intended use

Research on option-preserving agents, delayed specification, safe self-improvement, adaptive multi-objective control, and auditable code evolution.

## Main algorithmic contribution

Counterfactual Goal Frontier combines five experts—immediate progress, raw empowerment, expected FGC, robust FGC, and lower-tail FGC—and updates their weights from revealed counterfactual outcomes. It chooses an actual expert recommendation, preserving the no-regret interpretation of the update.

## Supported claims

- The implementation can preserve meaningful goal feasibility better than raw state-count empowerment in the included tasks.
- The adaptive router improved mean paired utility over the best fixed policy in the 12-seed procedural evaluation.
- The semantic FGC planner solved most episodes in the included MiniGrid suite.
- Experimental code can be generated, tested, benchmarked, and advanced to an isolated candidate branch.

## Unsupported claims

- General intelligence or open-ended autonomous scientific discovery.
- Security of the local-test backend on an untrusted host.
- Direct evidence about consciousness, quantum collapse, or cosmology.
- Guaranteed performance outside the tested task distributions.

## Primary risks

Benchmark overfitting, semantic-state privilege, memory poisoning, evaluator gaming, unsafe generated code, and misleading extrapolation from synthetic tasks.

## Mitigations

Independent external tasks, holdouts, paired multi-seed tests, immutable authority policy, network separation, AST scanning, Git worktrees, candidate/canary staging, provenance hashes, and no automatic stable merge.
