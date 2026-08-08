# Advanced architecture — FGC Growth Agent v0.4

## 1. Two-plane design

### Research plane

The research process can retrieve allowlisted scholarly material through read-only HTTPS, construct a bounded curriculum, admit evidence through Memory Sentry, schedule experiments, and update numerical or declarative models.

### Code plane

Candidate code runs in a disposable Git worktree with Bash and Python. The preferred runtime is gVisor or rootless Docker with no candidate network, no credentials, no host root, no Docker socket, resource limits, and a read-only container root.

The research plane cannot convert web text directly into executable authority. The code plane cannot change the research policy or sandbox governor.

## 2. Scientific loop

```text
observe evidence
    ↓
admit or quarantine memory
    ↓
update hypothesis/archive statistics
    ↓
rank experiments by gain + information + novelty − cost − risk
    ↓
run bounded experiment in disposable worktree
    ↓
tests + adversarial benchmark + calibration
    ↓
candidate commit
    ↓
paired multi-seed canary gate
    ↓
canary branch
    ↓
human-reviewed stable merge
```

## 3. Uncertainty-aware router

The context vector is:

```text
risk, goal entropy, world-model entropy, nuisance complexity
```

A transparent polynomial map adds squared and pairwise interaction terms. Bootstrap logistic models estimate the probability that the robust-goal expert should dominate.

For ensemble probabilities `p_i`:

```text
p_mean = mean_i p_i
u = std_i p_i
```

The deployed mixture is bounded by:

```text
p_robust = clip(p_mean + β · u · (0.30 + 0.70 · risk), 0, 1)
```

Uncertainty is not treated as evidence for a hidden state. It only invokes a conservative preference for preserving robust feasible goals.

## 4. Frontier benchmark

The benchmark holds the evaluator outside the mutation surface. It includes:

- in-distribution cases;
- nuisance-state extrapolation;
- corrupted contextual sensors;
- hidden-regime shift;
- near-boundary decisions;
- mean utility, worst decile, CVaR, regret, Brier score, and expected calibration error.

The aggregate score penalizes a model that wins on average but fails badly on one suite or becomes poorly calibrated.

## 5. Bayesian experiment portfolio

For experiment `e`, the scheduler uses a score of the form:

```text
posterior expected gain
+ exploration × uncertainty
+ novelty × distance from archive
+ information value
− cost
− risk
```

A diversity bonus is added during portfolio construction, preventing every slot from being spent on nearly identical router tuning.

## 6. Diversity archive

Outcomes occupy behavior cells determined by normalized descriptors such as:

- algorithmic novelty;
- robustness focus;
- deployment distance.

Only the highest-quality outcome in each cell is an elite. This creates a small quality-diversity archive rather than one fragile optimization lineage.

## 7. Memory Sentry

Every persistent memory item has:

- source type;
- claim key and value;
- content hash;
- trust score;
- quarantine flag and reasons;
- timestamp.

Instruction-like content, capability-manipulation language, credential requests, shell commands, and active-content markers are quarantined. Retrieval excludes quarantined and low-trust records.

## 8. Provenance

Every major event can be appended to a SHA-256 hash chain. Editing an earlier event invalidates every following link. This does not prevent deletion by a host administrator, but it detects ordinary record tampering.

## 9. Promotion stages

- `main`: stable human-controlled baseline;
- `candidate`: automatically committed experimental code that passed local tests and an absolute benchmark threshold;
- `canary`: candidate code that also passed paired multi-seed bootstrap validation;
- stable merge: manual only.

A canary is accepted only if the lower 95% bootstrap bound exceeds the configured gain and worst-decile regressions stay within tolerance.
