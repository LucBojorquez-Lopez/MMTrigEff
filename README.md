# MMTrigEff

A study of the ATLAS Muon Micromegas (MM) trigger efficiency and
fake-trigger rate at future, higher LHC luminosities.

Given real data collected at current luminosities, this pipeline fits a
Poisson-rate noise/signal model per detector cell from real ART-hit data,
extrapolates it to hypothetical target luminosities (20,000 / 50,000 /
75,000, and beyond), and computes two deliverables:

1. **Trigger efficiency** at those luminosities.
2. **Fake-trigger rate** — how often electrical/cavern noise ALONE (no
   real muon) would satisfy the trigger's coincidence condition.

It also includes a calibration of how much the model's per-cell
predictions can be trusted against real, held-out data, corrected error
bars for both deliverables, a sensitivity comparison across a few
trigger-algorithm definitions, and a direct real-vs-model comparison at
the full multi-layer score level (which surfaced a real hardware finding
at detector sector boundaries).

## Start here

- **New to this project?** Read [`docs/ONBOARDING.md`](docs/ONBOARDING.md)
  top to bottom — it explains the physics, the model, and every stage of
  the pipeline.
- **Want to run something?** [`docs/MANUAL.md`](docs/MANUAL.md) has
  environment setup, Condor conventions, and a worked example for every
  deliverable.
- **Looking for the exact command used to produce a specific result?**
  [`docs/COMMANDS.md`](docs/COMMANDS.md) is a curated, chronological
  command log.

## Layout

```
src/     all pipeline code (Python + C++ ROOT macros)
data/    merged ROOT/npz outputs (gitignored -- see docs/MANUAL.md)
condor/  Condor job wrapper scripts
docs/    onboarding overview, instructions manual, command log
```

The working copy of this repo lives on EOS
(`/eos/user/l/lbojorqu/mmtrigstudies/MMTrigEff/`) specifically so code and
data (`data/`) can sit side by side — every path in `src/`/`condor/` is
computed relative to the script's own location, so the repo works from
any clone location, but `data/` (real outputs, not code) only exists on
this EOS working copy, not in what's pushed to GitHub.

## Provenance

This repo is a curated migration of the current, working pipeline out of
a much larger development directory that also held several earlier,
abandoned analysis directions — see `docs/ONBOARDING.md` §9 for details.
