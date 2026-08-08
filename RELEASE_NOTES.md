# Release notes — v0.5

## New research layer

- Counterfactual Goal Frontier adaptive expert router.
- Procedural delayed-goal, non-stationary and OOD benchmark.
- Twelve-seed paired validation with bootstrap interval.
- Standard MiniGrid semantic-planning evaluation.

## Reliability fixes

- Fixed `scientist-cycle` use of `cycle_stamp` before assignment.
- Added clean-checkout `src/` import configuration for pytest.
- Added an orchestrator regression test.
- Removed a recursive-closure memory/performance defect in exact goal reachability.
- Added closed-form binary lower-tail CVaR evaluation.

## Security hardening

- Every auto-promoted Python file now passes the AST static guard.
- Forbidden imports/calls block candidate promotion even when tests pass.
- Added a regression test for a passing-but-unsafe experimental plugin.

## Validation

- Full stable test suite: recorded in `results/VALIDATION_V0.5.json`.
- Sandbox test suite: recorded in `results/lab_full_test_v0.5.json`.
- External MiniGrid results: `results/minigrid_external_v0.5/`.
- Delayed-goal results: `results/GOAL_FRONTIER_VALIDATION_V0.5.json`.
