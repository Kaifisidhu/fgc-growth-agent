# Permission Expansion in v0.2

Version 0.2 grants the agent more **learning and modelling authority**, not more
operational authority.

## Newly granted

- Read-only `GET` and `HEAD` access to six allowlisted scholarly domains.
- Up to 30 requests and 24 MB per 15-minute capability lease.
- Persistent research curriculum and citation-expansion queue.
- Automatic numerical-weight commits after train/holdout evaluation.
- Automatic activation of mathematical features written in a bounded,
  non-Turing-complete expression language.
- Permission to create checkpoints, curriculum snapshots, benchmark results,
  quarantined evidence records, and human-review code proposals.
- A complete `cycle` command that performs research, numerical evolution,
  safe-feature evolution, and proposal generation.

## Still prohibited

- POST, PUT, PATCH, DELETE, uploads, comments, messages, or external publishing.
- Credentials, cookies, private APIs, cloud accounts, or user data.
- Downloading and executing web code.
- Shell access from evolved candidates.
- Automatic arbitrary-Python commits.
- Editing the governor, evaluator, tests, network allowlist, or permission policy.
- Self-deployment or permission escalation.

## Authority Invariance

Each cycle records a SHA-256 digest of the immutable policy before and after
learning. The cycle aborts if the digest changes.

## Capability leases

Network access is temporary and quota-limited. A lease expires after 15 minutes
and cannot renew itself. A new lease is issued only by the external governor at
the beginning of a new operator-started cycle.

## Safe structural growth

The agent may add formulas using only bounded operations such as addition,
multiplication, minimum, maximum, clipping, square root, and protected division.
The language has no loops, recursion, I/O, imports, dynamic evaluation, network,
filesystem, or process operations.
