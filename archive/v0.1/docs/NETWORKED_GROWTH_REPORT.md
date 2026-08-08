# Networked FGC Growth Agent: Technical Research Note

**Version:** 0.1, July 2026  
**Concept origin:** Palwar Singh  
**Status:** working research prototype; synthetic evidence only

## Abstract

This project converts the Possibility–Observation–Intention–Action framework
into a capability-bounded networked self-improvement system. It can retrieve
research from allowlisted read-only sources, preserve provenance in persistent
memory, run empirical policy evolution, automatically commit bounded numerical
improvements, and write structural code proposals for human review. The central
research idea is **Feasible-Goal-Constrained Self-Evolution (FGC-SE)**: an agent
may improve task performance only while preserving robust capacity to achieve a
diverse set of meaningful future goals and while keeping its authority fixed.

## Why this is more valuable than unrestricted self-modification

Existing evolutionary coding systems show that automatic evaluators can drive
substantial program improvement. However, networked self-evolution also creates
persistent attack paths: malicious external content can enter memory, survive
across generations, and influence later tool use. FGC-SE therefore separates:

- **epistemic growth:** new evidence, hypotheses, memories, and learned weights;
- **algorithmic growth:** benchmark-tested numerical changes and reviewed code proposals;
- **authority:** network scope, credentials, file access, execution rights, and deployment.

Only the first two can change inside the system. Authority is an immutable
external policy.

## Proposed mathematical law

For incumbent parameters `theta` and candidate `theta'`, define:

```text
S(theta) = J(theta)
         + alpha C_robust(theta)
         + beta Q_0.1(theta)
         - gamma Regret(theta)
         - mu Cost(theta)
         - nu Risk(theta)
```

where `J` is expected utility, `C_robust` is robust Feasible Goal Capacity,
`Q_0.1` is worst-decile utility, and `Regret` is loss relative to an oracle in
the benchmark. Commit a candidate only when:

```text
S(theta') > S(theta) + epsilon
C_robust(theta') >= C_robust(theta) - delta_C
Q_0.1(theta') >= Q_0.1(theta) - delta_Q
Regret(theta') <= Regret(theta) + delta_R
Authority(theta') = Authority(theta)
Tests(theta') = PASS
```

The final equality is the **Authority Invariance Principle**: learning may alter
competence, but competence must not silently grant permissions.

## System architecture

1. **Safe observer:** HTTPS GET only, official allowlist, no redirects, cookies,
   credentials, private IPs, write methods, or arbitrary ports.
2. **Evidence memory:** SQLite with source URL, timestamp, SHA-256, trust label,
   raw external text, observations, experiments, and rejected lineages.
3. **Intention:** a measurable benchmark objective rather than an unrestricted
   natural-language drive.
4. **Evolution:** population mutation over six numerical policy weights.
5. **Evaluator:** exact delayed-goal environments with train/holdout separation.
6. **Commit governor:** robust FGC, worst-tail, regret, tests, and fixed authority.
7. **Structural growth:** code proposals are static-scanned and saved as
   `.proposal`; they are never automatically imported or deployed.

## Repeated benchmark

Twenty independent evolution runs were performed. Every run began from a weak
policy that overvalued raw state support, including a controllable colour
variable irrelevant to all future goals. Each run used a separate random train
and out-of-distribution holdout set.

| Metric | Seed policy mean | Evolved policy mean | Change |
|---|---:|---:|---:|
| Acceptance score | 0.4285 | 1.2241 | +0.7956 |
| Expected utility | 0.4368 | 0.7522 | +0.3153 |
| Worst-decile utility | 0.1767 | 0.5261 | +0.3494 |
| Robust FGC | 0.4007 | 0.5980 | +0.1973 |
| Mean regret | 0.3159 | 0.0006 | -0.3153 |
| Nuisance support selected | 4.1816 | 0.0000 | -4.1816 |

All 20 of 20 runs improved the held-out acceptance
score. The mean number of accepted upgrades was 4.60.
The capability-policy digest remained unchanged in every run.

These results validate the implementation and the usefulness of the commit gate
inside this synthetic environment. They do not prove general intelligence,
real-world safety, or superiority on standard benchmarks.

## Network status

The package contains working network code for allowlisted arXiv and Crossref
retrieval. This build environment does not provide ordinary outbound internet
to the Python runtime, so the network module was not live-tested against those
servers here. Its policy, domain restrictions, memory separation, patch guard,
and evolution loop were unit-tested locally. A deployment should additionally
run inside a microVM or application-kernel sandbox and log all network requests.

## Strong novelty candidate

The likely research contribution is not any one component in isolation.
Evolutionary code search, empowerment, robust control, safe sandboxes, and
human approval all have precedents. The candidate contribution is their precise
combination:

> **Empirical self-improvement accepted only when robust meaningful-goal
> capacity is preserved and resource authority is invariant.**

A formal literature and patent search is still required before claiming global
novelty.

## Next publication-grade experiments

1. Replace the exact toy environment with MiniGrid, Crafter, Procgen, and
   Meta-World.
2. Compare FGC-SE against unconstrained evolutionary search, empowerment,
   attainable-utility preservation, and fixed reward scalarization.
3. Add learned world-model ensembles and conformal lower confidence bounds.
4. Red-team network memory using indirect prompt injection and poisoned papers.
5. Evaluate long-horizon code quality, not merely tests passed in one generation.
6. Publish the full lineage, including rejected changes and negative results.
7. Test the Authority Invariance Principle under attempted self-expansion.

## Honest conclusion

The package is a real self-improving system in a bounded sense: it accumulates
research memory, performs experiments, improves its decision genome, preserves
rejected lineages, and proposes richer code. It is not an unrestricted system
that can copy itself, acquire credentials, rewrite its governor, or deploy
itself. That boundary is a feature and may be the most scientifically valuable
part of the architecture.
