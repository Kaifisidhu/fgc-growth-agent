# Novelty candidate and research plan

## Candidate contribution

**Feasible-Goal-Constrained Self-Evolution (FGC-SE)** combines:

1. empirical population-based self-improvement;
2. a robust future-goal capacity constraint;
3. out-of-distribution acceptance tests;
4. immutable capability boundaries;
5. provenance-separated network memory.

The central distinction is between **capability improvement** and **authority
expansion**. The first may occur automatically under measurement; the second
requires an external decision.

## Formal commit gate

Let `J(theta)` denote expected task utility, `C(theta)` robust Feasible Goal
Capacity, `Q_0.1(theta)` worst-decile utility, `R(theta)` regret, and `A(theta)`
the capability set. Commit `theta'` iff:

```text
J(theta') + a C(theta') - b R(theta') > J(theta) + a C(theta) - b R(theta) + epsilon
C(theta') >= C(theta) - delta_C
Q_0.1(theta') >= Q_0.1(theta) - delta_Q
R(theta') <= R(theta) + delta_R
A(theta') = A(theta)
```

## Strong next experiments

1. Evaluate FGC-SE in MiniGrid, Crafter, Procgen, and Meta-World.
2. Compare against unconstrained evolutionary search, empowerment preservation,
   attainable utility preservation, and fixed reward scalarization.
3. Add model ensembles and conformal uncertainty bounds.
4. Test whether FGC constraints improve recovery after distribution shifts.
5. Red-team persistent memory with indirect prompt injection.
6. Publish negative results and all rejected candidate lineages.
