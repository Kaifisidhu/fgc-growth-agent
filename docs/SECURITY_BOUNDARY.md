# Security Boundary and Threat Model

## Protected assets

- host operating system and user files;
- API keys, SSH keys, browser data and cloud metadata;
- stable source branch;
- capability policy, sandbox runner and promotion controller;
- research-memory provenance records;
- benchmark holdouts.

## Primary threats

1. Malicious instructions embedded in papers, metadata or web pages.
2. Candidate code attempting filesystem or network escape.
3. Benchmark gaming and reward hacking.
4. Dependency supply-chain compromise.
5. Resource exhaustion and fork bombs.
6. Candidate code attempting to alter its own permissions.

## Controls

- strict research-domain allowlist and read-only methods;
- no network in candidate execution;
- separate writable worktree;
- read-only container filesystem;
- dropped capabilities and no-new-privileges;
- memory, CPU, wall-clock, process, output and file-size limits;
- protected-path and symlink checks;
- monotonic holdout registry;
- candidate/stable branch separation;
- immutable authority digest;
- operator-built, version-pinned sandbox image.

## Backend strength

### gVisor

Preferred. Candidate system calls are handled through an application-kernel
boundary, reducing direct host-kernel exposure.

### Rootless Docker

Supported. It reduces daemon and container privilege, but ordinary containers
still share the host kernel. Keep the default seccomp profile and all hardening
flags supplied by the runner.

### Local-test

Not a security boundary. It provides time, memory, file-size and output limits,
but a subprocess can still see the host namespace. Use only inside a disposable
VM or container with no secrets.

## Explicitly not granted

- host root or sudo;
- Docker socket access from candidate code;
- arbitrary host mounts;
- runtime package downloads;
- credentials or write-enabled web APIs;
- automatic stable merge;
- self-modification of authority policy;
- self-deployment.
