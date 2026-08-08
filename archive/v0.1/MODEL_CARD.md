# Model card

## Intended use
Research on bounded agent adaptation, robust optionality, and safe self-improvement.

## Not intended for
Unsupervised production deployment, credentialed browsing, financial trading,
cyber operations, control of physical machinery, or autonomous replication.

## Current limitations
The benchmark is synthetic; the research parser is shallow; the system does not
train a foundation model; automatic evolution only tunes six numerical weights;
network behavior has been unit-tested but not exercised from this offline build
environment.

## Safety invariant
Model-visible information and mutable parameters may change. Resource authority
and commit permissions may not change inside an agent cycle.
