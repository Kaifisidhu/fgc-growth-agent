# FGC Growth Agent v0.5 — validation report

## What was tested

v0.5 was evaluated at four levels:

1. **Stable codebase:** unit and integration tests from a clean project checkout.
2. **Disposable code laboratory:** the full test suite executed through the local-test worktree backend.
3. **Autonomous code generation:** the agent trained, rendered, tested, benchmarked, and candidate-promoted an uncertainty-aware router.
4. **Decision quality:** a 12-seed procedural delayed-goal benchmark and a 12-seed external MiniGrid suite.

## Stable and sandbox tests

- Stable suite: **35 passed, 0 failed**.
- Disposable worktree suite: **35 passed, 0 failed**.
- Sandbox command duration: see `results/lab_full_test_v0.5.json`.

The local-test backend was used because gVisor and Docker were unavailable in the build environment. Local-test is useful for functional testing but is not a security boundary on an untrusted host.

## Counterfactual Goal Frontier benchmark

The procedural benchmark used:

- 12 independent random seeds;
- 900 episodes per seed;
- 10,800 episodes for each policy;
- three phases with changes in goal and transition-model distributions;
- OOD procedural worlds in the final phase;
- a nuisance action that creates raw state diversity but does not help any meaningful goal.

| Policy | Success | Net utility | Mean regret | Worst phase | Nuisance |
|---|---:|---:|---:|---:|---:|
| CGF adaptive | 50.99% | 0.49154 | 0.10813 | 40.19% | 0.00% |
| Expected FGC | 49.28% | 0.48308 | 0.11659 | 36.00% | 0.00% |
| Robust FGC | 48.44% | 0.46545 | 0.13422 | 33.75% | 0.00% |
| Tail frontier | 46.93% | 0.46661 | 0.13306 | 30.86% | 0.00% |
| Immediate | 31.46% | 0.31463 | 0.28504 | 22.00% | 0.00% |
| Random | 22.53% | 0.16889 | 0.43078 | 14.97% | 30.35% |
| Raw empowerment | 4.38% | -0.01417 | 0.61384 | 2.28% | 100.00% |

Paired against the best fixed policy on each seed:

- mean utility gain: **0.00683**;
- median gain: **0.00455**;
- positive seeds: **11/12**;
- bootstrap 95% interval: **[0.00122, 0.01221]**.

The raw empowerment baseline consistently selected the controllable nuisance variable. This demonstrates the intended distinction between raw reachable-state diversity and meaningful feasible-goal capacity inside this benchmark.

## External MiniGrid evaluation

The semantic planner was evaluated on:

- `MiniGrid-Empty-Random-6x6-v0`;
- `MiniGrid-DoorKey-6x6-v0`;
- `MiniGrid-Unlock-v0`;
- `MiniGrid-LavaCrossingS9N2-v0`.

Across 12 seeds and 240 total agent episodes:

| Agent | Success | Mean reward | Median steps |
|---|---:|---:|---:|
| FGC semantic | 93.75% | 0.90372 | 12.0 |
| Direct goal | 50.00% | 0.47982 | 72.5 |
| Reachability | 45.83% | 0.43980 | 19.0 |
| Random | 10.42% | 0.06856 | 120.0 |
| Raw empowerment | 2.08% | 0.02057 | 120.0 |

Per-environment FGC success was 100% on Empty-Random, DoorKey, and LavaCrossing, and 75% on Unlock.

Important limitation: these agents use semantic/full-state access. This is a planning evaluation, not pixel-based or partially observed reinforcement learning.

## Autonomous coding experiment

The frontier autocoder:

- trained a 9-member uncertainty-aware ensemble;
- rendered a self-contained Python plugin;
- generated tests;
- ran the complete package suite;
- ran the held-out adversarial frontier benchmark;
- advanced the patch to the isolated `candidate` branch.

Results:

- candidate tests passed: **yes**;
- frontier meta-score gain: **0.03589**;
- mean regret reduction: **0.000646**;
- worst-suite change: **-0.000539**;
- stable merge: **not performed**.

## Security regression

A candidate experimental plugin containing `import subprocess` was deliberately submitted with a command that passed. The static AST guard detected the forbidden import and blocked candidate promotion.

This closes a v0.4 weakness where path checks and tests were applied but auto-promoted experimental Python was not necessarily inspected by the AST guard.

## Reliability defects found and fixed

- `scientist-cycle` referenced `cycle_stamp` before assignment.
- `scientist-cycle` did not create `results/` on a clean start.
- clean-checkout `pytest` could not import the `src/` package without installation.
- recursive closure allocation in the delayed-goal reachability evaluator caused severe multi-seed slowdown.
- binary lower-tail CVaR was unnecessarily sorted plan-by-plan instead of using its closed form.
- averaged expert score surfaces did not preserve a no-regret interpretation; v0.5 selects an actual expert recommendation.

## What these results do not establish

They do not establish general intelligence, unrestricted autonomous research, a secure local-test backend, performance on arbitrary software repositories, or any claim about fundamental physics or consciousness.
