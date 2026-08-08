# Autonomous Code Lab Architecture

## 1. Separation of responsibilities

The v0.3 design deliberately separates four processes:

1. **Researcher** — retrieves read-only scholarly metadata.
2. **Governor** — creates experiments, issues capability leases, and evaluates results.
3. **Candidate sandbox** — runs generated code with Bash/Python/Git but no runtime network.
4. **Promotion controller** — advances only passing changes to an isolated candidate branch.

A web page cannot directly issue a shell command. Research text is reduced to
structured evidence signals before the governor may use it to form a hypothesis.

## 2. Git topology

```text
main       immutable laboratory baseline
candidate  best automatically accepted experimental code
experiment/<id> disposable branch and worktree
stable     external package source; never automatically changed
```

Every proposal receives its own worktree. Tests and benchmarks execute there.
The worktree is deleted after the experiment, while the Git commit and complete
JSON record remain.

## 3. Candidate-code authority

Inside the sandbox, candidate code can:

- create and edit files in its worktree;
- run Bash, Python, Git, pytest, ruff, mypy and coverage;
- compile ordinary local code;
- inspect the mounted candidate project;
- write temporary benchmark outputs.

It cannot, under the intended gVisor/rootless-Docker deployment:

- access the host filesystem outside the mounted worktree;
- access the internet or local network;
- obtain host credentials or metadata services;
- mount devices or filesystems;
- gain Linux capabilities;
- modify the running governor;
- directly move the candidate or stable Git references.

Git branch movement is performed by the governor after the sandbox exits.

## 4. Acceptance rule

A code proposal is eligible for candidate promotion only when all conditions hold:

```text
all commands return zero
all tests pass
holdout metric reaches its absolute threshold
holdout metric improves the incumbent by epsilon
changed paths are automatically promotable
no protected path changed
no symlink or traversal is introduced
diff size and file-count budgets are respected
capability-policy digest is unchanged
```

The first router proposal used `holdout_score_gain` as its monotonic promotion
metric. Future proposals must improve the registry value, not merely beat a
weak baseline.

## 5. Why the stable merge is separate

A benchmark can be incomplete or exploitable. Candidate code may overfit an
acceptance test while passing every automated check. Keeping stable merge
external creates time for new holdouts, adversarial tests, code review, and
reproducibility checks.
