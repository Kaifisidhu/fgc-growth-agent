# FGC Growth Agent

**Capability-bounded networked self-improvement prototype — July 2026**

This system turns the Possibility–Observation–Intention–Action framework into a
safe research architecture:

1. **Possibility:** retrieve recent papers from allowlisted read-only sources.
2. **Observation:** store external text as untrusted evidence with hashes and provenance.
3. **Intention:** define measurable benchmark objectives.
4. **Action:** generate bounded numerical policy mutations.
5. **Reaction:** test candidates on train and out-of-distribution scenarios.
6. **Creation:** commit only candidates that improve utility while preserving robust Feasible Goal Capacity.

## What can grow automatically

- research memory and provenance;
- evidence-derived signals;
- numerical decision weights;
- experiment history;
- candidate hypotheses and code proposals.

## What cannot grow automatically

- network permissions;
- credentials or private data access;
- shell or arbitrary code execution;
- the evaluator, safety governor, or commit gate;
- production deployment authority;
- code changes without human review.

This is intentional. Web-connected self-modifying agents can store malicious
instructions from external pages as persistent memory. The design therefore
separates **data evolution** from **authority evolution**.

## Safe Self-Evolution Acceptance Law

A candidate policy `theta'` replaces `theta` only if:

```text
Score(theta') > Score(theta) + epsilon
AND robust_FGC(theta') >= robust_FGC(theta) - tolerance
AND worst_decile_utility(theta') does not regress
AND holdout_regret does not increase
AND capabilities(theta') == capabilities(theta)
```

A compact objective is:

```text
Growth(theta') = Delta task utility
               + beta Delta robust feasible-goal capacity
               - lambda Delta regret
               - mu risk
               - nu computational cost
```

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . pytest
pytest -q
fgc-growth status
fgc-growth evolve --generations 24 --population 18
fgc-growth research "self-improving agents robust goal capacity"
```

The `research` command requires normal internet access and only contacts the
allowlisted arXiv/Crossref endpoints using HTTPS GET. The evolution benchmark
runs offline.

## Research claim

The novel candidate is not “an unrestricted AI that rewrites itself.” It is a
**Feasible-Goal-Constrained Self-Evolution rule**: improve performance while
preserving a robust set of meaningful future goals and preventing authority
expansion. The current evidence is synthetic and must be evaluated in standard
agent and robotics benchmarks before publication.

## Repeated benchmark result

Across 20 independent seeds, all 20 improved on out-of-distribution holdout
scenarios. Mean expected utility increased from 0.4368 to 0.7522, robust FGC
increased from 0.4007 to 0.5980, and mean regret fell from 0.3159 to 0.0006.
The immutable capability-policy digest remained unchanged in every run.

These are synthetic benchmark results, not evidence of real-world generality.
