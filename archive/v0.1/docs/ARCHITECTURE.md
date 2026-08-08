# Architecture

## Immutable governor

The capability policy is outside the mutable genome. It fixes network domains,
methods, byte budgets, write paths, and commit rights. The agent can observe the
policy digest but cannot edit or replace the policy during a growth cycle.

## Trust boundaries

- **External web:** untrusted data only.
- **Evidence memory:** provenance-preserving; never executable.
- **Mutable genome:** six bounded numerical coefficients.
- **Evaluator:** offline exact benchmark, not mutable by the genome.
- **Code proposals:** static-scanned and written with `.proposal`; never imported.
- **Commit:** automatic for numerical parameters only; code requires a person.

## Why not unrestricted network plus self-editing

A page can contain indirect prompt injection. If a self-evolving agent stores
that text as instruction, the attack can persist across future sessions. A
separate authority boundary ensures that learning new information never grants
new permissions.
