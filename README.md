> **Note on this repo:** this is v0.5.0, verified against `FGC_Growth_Agent_v0.5_SHA256.txt` (sha256 matches exactly). The original v0.1 release is kept for reference in `archive/v0.1/`. `RELEASE_NOTES.md` and `docs/VALIDATION_V0.5.md` have the full changelog and validation details.

---

# FGC Growth Agent v0.5

**A sandboxed self-improving research agent built around Feasible Goal Capacity.**

v0.5 moves beyond a single synthetic router. It adds:

- Counterfactual Goal Frontier (CGF), an online no-regret mixture of meaningful-goal experts;
- a procedural delayed-goal benchmark with three distribution shifts and OOD worlds;
- semantic planning on standard MiniGrid environments;
- automatic Python/Bash/Git experiments in disposable worktrees;
- uncertainty-aware frontier-router generation and candidate-branch promotion;
- AST scanning of all auto-promoted Python, including experimental plugins;
- a clean-install test path and a regression test for the full scientist-cycle orchestrator.

## Core idea

Raw empowerment can reward control over irrelevant variables. FGC instead asks:

> After this action, how many meaningful future goals remain achievable under uncertainty, cost, and risk?

CGF adds online counterfactual learning. Once a delayed goal and world regime are revealed, it evaluates how each expert would have performed and updates the expert mixture with a Hedge-style rule.

## Verified results

### Procedural delayed-goal benchmark

- 12 independent seeds;
- 900 episodes per seed;
- 10,800 episodes per policy;
- three non-stationary phases, with the final phase using OOD procedural worlds.

CGF adaptive achieved:

- success rate: **50.99%**;
- best fixed expected-FGC success: **49.28%**;
- worst-phase success: **40.19%** versus **36.00%**;
- mean utility gain over the best fixed policy per seed: **0.00683**;
- positive paired gain on **11/12** seeds;
- bootstrap 95% interval for mean gain: **[0.00122, 0.01221]**.

### External MiniGrid suite

Across 240 episodes on Empty-Random, DoorKey, Unlock, and LavaCrossing:

- FGC semantic planner: **93.75% success**;
- direct-goal planner: **50.00%**;
- reachability planner: **45.83%**;
- random: **10.42%**;
- raw empowerment planner: **2.08%**.

This is a planning benchmark, not end-to-end learned reinforcement learning. The agent uses semantic access to the environment state.

### Autonomous code laboratory

In the local-test backend inside this already isolated build container:

- full package suite passed inside a disposable Git worktree;
- the frontier autocoder generated a new uncertainty-aware router;
- candidate tests passed;
- adversarial frontier meta-score gain was **0.03589**;
- the patch advanced to the isolated `candidate` branch;
- no stable merge or authority expansion occurred.

## Install

Core package:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

With MiniGrid external evaluation:

```bash
pip install -e ".[all]"
python -m benchmarks.minigrid_external_suite --seeds 12
```

## Commands

```text
status                    Show capabilities, memory, and sandbox backends
research                  Retrieve allowlisted scholarly evidence
cycle                     Research + numerical + safe-formula growth
evolve                     Improve bounded numerical weights
evolve-features            Invent declarative mathematical features
lab-init                   Create/reset the disposable Git laboratory
lab-exec                   Run Bash/Python inside a worktree sandbox
frontier-autocode          Generate, test, benchmark, and candidate-promote a router
scientist-cycle            Run portfolio scheduling and provenance-tracked growth
goal-frontier-benchmark    Run the non-stationary delayed-goal benchmark
provenance-verify          Verify the hash-chained growth ledger
```

## Security boundary

Candidate code may use Bash and Python only inside the selected sandbox backend. Automatic promotion is restricted to experimental paths and now requires:

1. all commands to succeed;
2. benchmark thresholds to pass;
3. path and diff limits to pass;
4. no symlinks or traversal;
5. every changed Python file to pass the AST static guard;
6. unchanged capability-policy digest.

Automatic stable merge, deployment, credential access, network access for candidate code, and capability self-expansion remain disabled.

## Limitations

- `local-test` is not a security boundary; use gVisor or rootless Docker outside an already isolated environment.
- MiniGrid evaluation uses semantic/full-state planning, not pixels or partial-observation learning.
- The procedural benchmark is synthetic and needs independent replication.
- The scientist cycle can exceed short interactive execution limits; run it from a persistent local process or service timer.
- No result here proves a new law of physics or general intelligence.
