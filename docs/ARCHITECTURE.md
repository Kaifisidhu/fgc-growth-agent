# Architecture v0.2

## Immutable governor

The policy fixes network domains, methods, quotas, mutable paths, expression
limits, and commit rights. Each growth cycle verifies the policy digest before
and after adaptation.

## Capability lease

The governor issues a 15-minute lease with request, byte, and write budgets. The
agent cannot renew or enlarge the lease.

## Trust boundaries

- **External web:** untrusted evidence.
- **Quarantine:** instruction-like or low-quality evidence excluded from
  automatic curriculum promotion.
- **Evidence memory:** provenance, hashes, quality, risk, and experiment history.
- **Numerical genome:** bounded coefficients; automatic commit permitted.
- **Feature program:** non-Turing-complete formulas; automatic commit permitted.
- **Python proposals:** static-scanned `.proposal` files; never imported
  automatically.
- **Governor/evaluator/tests:** operator-owned and immutable to the agent.

## Growth loop

```text
allowlisted research
  -> provenance + quarantine
  -> evidence signals
  -> bounded curriculum
  -> numerical evolution
  -> safe feature evolution
  -> train / holdout / transfer gates
  -> parameter and formula commit
  -> human-review Python proposal
```

## Why formulas may auto-commit but code may not

The feature DSL contains no loops, imports, I/O, network access, filesystem
access, processes, dynamic evaluation, or permission operations. Arbitrary
Python has a much larger semantic attack surface and remains review-gated.
