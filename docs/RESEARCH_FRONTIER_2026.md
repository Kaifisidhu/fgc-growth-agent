# Research frontier informing v0.4

The design was shaped by the following current research directions.

## Open-ended self-improvement

- **Darwin Gödel Machine** (arXiv:2505.22954): empirically evaluates self-generated coding-agent changes and preserves an archive of descendants.
- **A Self-Improving Coding Agent** (arXiv:2504.15228): demonstrates that an agent can edit its own harness and improve coding-benchmark results.
- **HyperAgents** (arXiv:2603.19461) and **DARWIN** (arXiv:2602.05848): explore higher-level or dynamically rewritten self-improvement mechanisms.
- **Observability-Driven Automatic Evolution of Coding-Agent Infrastructure** (arXiv:2604.25850): emphasizes evolution of the agent harness using operational evidence.

FGC v0.4 adopts empirical self-modification but adds feasible-goal preservation, calibration, staged promotion, and authority invariance.

## Long-horizon evaluation

- **SWE-EVO** (arXiv:2512.18470): reports that long-horizon repository evolution remains much harder than isolated coding tasks.

FGC therefore keeps a provenance ledger, a quality-diversity archive, and canary validation rather than assuming a short benchmark win remains beneficial over many generations.

## World-model evaluation

- **How Should World Models Be Evaluated?** (arXiv:2606.15032): argues for decision-centric evaluation, including uncertainty and whether abstention improves safety.
- **Towards Reducible Uncertainty Modeling for Reliable Agents** (arXiv:2602.05073): separates uncertainty types for consequential open-world actions.

FGC v0.4 adds bootstrap disagreement, calibration scores, distribution shifts, and risk-conditioned conservative routing.

## Persistent-memory security

- **From Untrusted Input to Trusted Memory** (arXiv:2606.04329): presents a systematic study and benchmark of memory poisoning.
- **OEP** (arXiv:2605.18930): shows that locally correct but non-transferable experiences can poison reflective self-evolution.
- **When Agents Remember Too Much / GhostWriter** (arXiv:2607.06595): demonstrates high injection and activation rates against long-term agent memory.
- **Safety in Self-Evolving LLM Agent Systems** (arXiv:2606.23075): treats self-evolution as a security multiplier rather than a one-time static risk.

FGC responds with structured memory admission, quarantine, source trust, consensus adjustment, provenance hashes, and a strict separation between evidence and executable instructions.

## Remaining novelty claim

The strongest defensible project claim is not “a fully autonomous intelligence.” It is the integration of:

1. Feasible Goal Capacity as an option-preservation objective;
2. uncertainty-aware contextual routing between standard and robust goal experts;
3. Bayesian, diversity-aware experiment selection;
4. memory-poisoning controls;
5. authority-invariant candidate and canary evolution.

A publication-quality novelty claim still requires a systematic literature review and comparisons on external environments.
