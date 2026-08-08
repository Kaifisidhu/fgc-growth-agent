# FGC Growth Agent

An agent whose action policy is a weighted mixture of experts — goal alignment, empowerment, information, effort, and safety — with the mixture weights themselves adapted online via a metacognitive signal (prediction surprise, low energy). See `EQUATIONS.md` for the proposed mathematical core (labeled explicitly as proposed, not established physics/theory).

## ⚠️ This repo is incomplete — source code not yet uploaded

Only supporting documents have arrived so far:

- `EQUATIONS.md` — the proposed APFM (possibility-field policy) mathematical core: policy mixture, adaptive free-weight law, learned world transition model.
- `CLEAN_RELEASE_VALIDATION.json` — a release validation report claiming **version 0.5.0**, 35 passing tests, and a built wheel `fgc_growth_agent-0.5.0-py3-none-any.whl`.
- `FGC_Growth_Agent_v0.1_SHA256.txt` — a checksum for `FGC_Growth_Agent_v0.1.zip`.

**Note the version mismatch:** the checksum file is for a **v0.1** zip, but the validation report is for **v0.5.0**. These may be two different snapshots — worth confirming which is the one to ship. Neither the v0.1 zip nor the v0.5.0 source/wheel has been uploaded yet, so there's no code in this repo to verify against either checksum.

Send the actual source (zip or wheel) and I'll verify the SHA256, extract it, and fill this repo in properly.
