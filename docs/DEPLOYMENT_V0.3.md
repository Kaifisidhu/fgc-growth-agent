# Deployment Guide v0.3

## Recommended host

Use a dedicated Linux machine or VM without personal files or credentials.
Create a separate non-admin user. Prefer rootless Docker plus gVisor. Do not
mount the Docker socket into the candidate container.

## 1. Build the pinned tool image

```bash
./scripts/build_code_lab_image.sh
```

For research deployment, replace image tags in the Dockerfile with immutable
package/image digests after validating them in your environment.

## 2. Verify tests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . pytest
pytest -q
```

## 3. Initialize the lab

```bash
fgc-growth --root "$PWD" lab-init --backend gvisor
fgc-growth --root "$PWD" lab-status --backend gvisor
```

## 4. Run a code experiment

```bash
fgc-growth --root "$PWD" autocode --backend gvisor
```

## 5. Run the complete loop

```bash
fgc-growth --root "$PWD" advanced-cycle --backend gvisor
```

Add `--offline` to disable scholarly retrieval while retaining model and code
experiments.

## 6. Continuous scheduling

Review and install the supplied systemd unit and timer. The timer starts the
operator-controlled governor; candidate code still executes in a separate
no-network sandbox.

```bash
systemctl --user daemon-reload
systemctl --user enable --now fgc-growth.timer
```

## 7. Promotion workflow

Automatic acceptance updates only the laboratory `candidate` branch. Before a
stable merge:

1. inspect the JSON experiment record;
2. inspect the Git diff;
3. rerun tests with a fresh sandbox image;
4. run new holdouts unknown to the candidate;
5. scan dependencies and licenses;
6. manually cherry-pick the selected commit into stable.
