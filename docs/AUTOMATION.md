# Running recurring growth cycles

The package does not run in the background merely because it exists. To feed it
new research continuously, install it on a machine with network access and use
an external scheduler.

## Manual cycle

```bash
./scripts/run_growth_cycle.sh
```

## Offline test cycle

```bash
./scripts/run_growth_cycle.sh --offline
```

## systemd user timer

Copy `deploy/fgc-growth.service` and `deploy/fgc-growth.timer` into
`~/.config/systemd/user/`, update the project path if necessary, then run:

```bash
systemctl --user daemon-reload
systemctl --user enable --now fgc-growth.timer
systemctl --user list-timers
```

The supplied service uses `NoNewPrivileges`, a read-only home directory, a
restricted writable path, no Linux capabilities, and no write/execute memory.
A container or microVM is still recommended for research deployment.
