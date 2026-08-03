# MicroMegas Trigger Efficiency & Fake-Trigger-Rate: Pipeline Overview

Welcome. This document explains what this project computes, why, and how the
code implements it. It's written for someone with general physics/software
background but no prior context on this specific pipeline. Read top to
bottom once, then use the section headers to come back to specific pieces.

All code lives in `src/`. Condor job wrapper scripts live in `condor/`.
Small reference data (per-run luminosity tables, Condor input file lists)
lives alongside the code in `src/` (every script that reads them resolves
the path relative to its own directory, so they need to sit next to the
code, not in a separate data folder). Merged/large data outputs (ROOT
files, `.npz` caches) live on EOS — see `docs/MANUAL.md` for exact paths.
Jobs run on HTCondor (CERN batch). `docs/COMMANDS.md` has a curated,
chronological log of the actual commands used to build this pipeline's
deliverables — when in doubt about the precise invocation of a script,
check there.

---

## 1. What problem are we solving?

The ATLAS Muon Micromegas (MM) detector has a hardware trigger that looks
for a coincidence of hits ("ART hits") across multiple detector layers along
a muon's path, within a narrow time and channel window. We want to know:

1. **Trigger efficiency at future, higher luminosity.** Real data was
   collected at luminosities in the 14,000–24,000 range (arbitrary lumi
   units used throughout this project). We need to *predict* the trigger
   efficiency at 20,000 / 50,000 / 75,000 (and beyond), where cavern
   background and electrical noise occupancy will be higher and more likely
   to interfere with genuine muon signal.
2. **Fake-trigger rate at future luminosity.** How often would noise ALONE
   (no real muon at all) satisfy the same >=4-layer coincidence condition,
   producing a fake trigger? This matters for trigger rate/bandwidth
   planning.

Both questions require the same underlying decomposition: for every
detector cell, split the observed ART-hit rate into a **noise** component
(electrical + cavern background, which scales with luminosity) and a
**signal** component (genuine muon-induced hits, roughly luminosity-
independent), fit each vs. luminosity from real data, then extrapolate and
recombine at a hypothetical target luminosity.

A third question, added after the initial model was cross-validated (see
§10-§12 below), turned out to matter a lot: **how much do we trust this
model's per-cell predictions?**, and separately, **how sensitive are the
two headline numbers to the exact trigger-algorithm definition** (coincidence
window width, layer-count threshold)?

---

## 2. Detector geometry / conventions cheat-sheet

You'll see these terms and index conventions everywhere in the code:

- **Sector**: one of 32 (16 on the A-side, 16 on the C-side). Human-numbered
  ±1..±16; internally stored as `storage = human_to_storage(h)`, an index
  0–31 with no sign (A-side 0–15, C-side 16–31). `human_to_storage` /
  `storage_to_human` are reused verbatim across nearly every script.
  Sectors alternate **large** (odd human-numbered) and **small** (even
  human-numbered) — this distinction turned out to matter a lot, see §13.
- **Layer**: 1–8 (a muon crosses up to 8 MM detector layers). The 8 layers
  within one quadruplet follow an **X-X-U-V-U-V-X-X** strip pattern:
  layers {1,2,7,8} are X (0-degree/precision) strips, {3,4,5,6} are U/V
  (small stereo-angle) strips.
- **Channel**: each layer has 8192 readout channels.
- **VMM**: a front-end ASIC reading 64 consecutive channels. 128 VMMs per
  layer (`VMM = channel // 64`), globally indexed 0–127.
- **MMFE8**: a front-end board holding 8 adjacent VMMs (512 channels). 16
  MMFE8 boards per layer (`MMFE8 = channel // 512` = `VMM // 8`), indexed
  0–15.
- **relBCID**: relative bunch-crossing ID, how many BCs away from the
  expected time a hit arrived. The "in-time" window is `[-5, +5]`, 11 slots.
  A single (VMM, relBCID) pair can hold **at most one** recorded ART hit —
  this is a hardware fact (confirmed empirically: 0 collisions observed in
  607M hits), and it's the reason a lot of this project's math works out to
  clean Poisson/Binomial closed forms instead of needing Monte Carlo. The
  slot index `r` used throughout the code maps directly to relBCID via
  `r = relBCID + 5` (r=0 ↔ relBCID=-5, ..., r=10 ↔ relBCID=+5) — this
  convention matters for the "window8" algorithm variant in §12.
- **Sector −6**: known to behave badly (hardware issue) and is excluded
  almost everywhere in this project. Look for `EXCLUDE_STORAGE =
  human_to_storage(-6)` / `EXCLUDED_SECTOR_HUMAN = -6`.
- **Track state / crossing**: a muon's linear trajectory intersects a given
  (sector, layer) at one specific channel — this is a "track-state
  crossing." A single muon typically has 8 crossings (one per layer); a
  muon whose path overlaps two adjacent sectors can have up to 16 (up to 8
  per sector). Each crossing is evaluated independently for trigger-
  efficiency purposes.
- **Trigger condition**: a muon fires the trigger if ART hits are found in
  >=4 of its (up to 16) crossings, each within **±16 channels** of the
  crossing's own track channel (the "channel window"). Confirmed explicitly:
  for a two-sector muon, its crossings from BOTH sectors are POOLED into
  one combined count against the >=4 threshold — this is the physically
  correct model, not a simplification to fix, and every script that builds
  this score (`fake_trigger_rate.py`, `toy_mc.py` Stage 2,
  `toy_efficiency_mmfe8_v2.py` Stage 1, and the real baseline
  `accumulate_efficiency.C`) already does this correctly with no
  single-sector restriction anywhere in the core pipeline. This ±16 window
  and this >=4 threshold are the project's *baseline* algorithm definition;
  §12 covers two deliberate variants of each (narrower window, higher
  threshold) built for a direct sensitivity comparison.

---

## 3. The physical model, in one paragraph

For a given detector cell (a specific VMM or MMFE8, at a specific relBCID
slot), the true, physical process generating ART hits is a **Poisson
process**: noise-origin candidates arrive at rate `lambda_noise(lumi)`
(scales linearly with luminosity), and genuine muon-signal candidates
arrive at a separate, luminosity-independent rate `lambda_signal`. Because
a (VMM, relBCID) cell can report at most one hit, if both a noise and a
signal candidate "want" the same cell in the same event, only one survives
— chosen, by a standard property of Poisson superposition, with probability
proportional to each origin's own rate share. This is where the trigger
efficiency actually *degrades* relative to a naive "just add up the two
rates" expectation: signal candidates can lose their cell to a noise
candidate, and vice versa.

Everything downstream — how rates are fit from real data, how they're
extrapolated, and how a final trigger-firing probability is computed — is
built around making this Poisson-superposition picture *exact*, analytically,
with **no Monte Carlo sampling** anywhere in the current pipeline (Stage 2's
per-muon replica sampling is the one partial exception, folding in Stage 1's
own fit uncertainty — see §5.5). This is a deliberate, fairly recent
redesign (see §9) that replaced an earlier version which *did* use Monte
Carlo sampling; you may still see references to the older approach in some
file names/comments.

---

## 4. Pipeline stages, at a glance

```
 ┌─────────────────────┐     ┌──────────────────────┐
 │  DATA COLLECTION     │     │  DATA COLLECTION      │
 │  (noise rate+shape)  │     │  (signal rate+shape)  │
 │  art_noise_vmm.py    │     │  art_signal_vmm_mmfe8_ │
 └──────────┬───────────┘     │  multirun.py +         │
            │                 │  art_signal_relbcid_   │
            │                 │  dist_residual_...py    │
            │                 └──────────┬─────────────┘
            ▼                            ▼
 ┌───────────────────────────────────────────────────────┐
 │  FITTING (fit_relbcid_rates.py, called from            │
 │  toy_efficiency_inputs.py's v2 loaders)                │
 │  -> real_grids_v2.npz (build_real_grids_v2.py)          │
 └───────────────────────┬─────────────────────────────────┘
                          ▼
 ┌───────────────────────────────────────────────────────┐
 │  STAGE 1: per-crossing exact success probability        │
 │  toy_efficiency_core.crossing_success_probability        │
 │  driven by toy_efficiency_mmfe8_v2.py (real muons)        │
 │  -> h_num_vmm/h_den_vmm, h_num_eta/h_den_eta               │
 └───────────┬───────────────────────────────┬─────────────┘
             │                               │
             ▼                               ▼
 ┌────────────────────────┐    ┌───────────────────────────┐
 │ CROSS-VALIDATION         │    │ STAGE 2: per-muon score      │
 │ plot_toy_efficiency_      │    │ aggregation (toy_mc.py)       │
 │ crossval.py vs real data  │    └─────────────┬─────────────────┘
 └────────────────────────┘                    ▼
                                  ┌───────────────────────────┐
                                  │ STAGE 3: plots                │
                                  │ plot_toy_mc.py,                │
                                  │ plot_toy_mc_dropoff.py          │
                                  └───────────────────────────────┘

 Separate deliverable, same core formula, signal forced to zero:
 ┌───────────────────────────────────────────────────────┐
 │  FAKE-TRIGGER RATE: fake_trigger_rate.py                 │
 │  -> plot_fake_trigger_rate.py /                            │
 │     plot_fake_trigger_rate_ratio.py                         │
 └───────────────────────────────────────────────────────┘

 Error propagation, real-vs-model calibration, algorithm variants:
 see §10-§13.
```

---

## 5. Stage-by-stage detail

### 5.1 Data collection

Two scripts read real NTUP files (via xrootd, on Condor) and fill ROOT
histograms — no fitting or modeling happens here, just counting.

**`art_noise_vmm.py`** — measures noise. Event selection: exactly one muon
in the event, all its track states in one sector; that sector is excluded,
and *every other* active sector (present in the event, not all-engines-
failed, not timed out) is a "noise-only" sample (no real muon crossed it
this event). For every in-time ART hit found there:
- `h_noise_hits`: 5D histogram `(sector, layer, VMM, relBCID, lumi_bin)` —
  did this *exact* cell fire this event (0 or 1, since a cell holds at most
  one hit)? This is the raw material for fitting noise's rate.
- `h_noise_trials`: 2D `(sector, lumi_bin)` — how many qualifying events.
  No VMM/relBCID/layer axis needed: the same event count is the correct
  denominator for every cell's occupancy question.
- `h_noise_channel_pos`: 2D `(VMM, channel-within-VMM)` — *where within its
  64 channels* a noise hit lands, pooled over all sectors/layers/relBCID
  for a given VMM. This is a pure *shape*, assumed relBCID-independent.

**`art_signal_vmm_mmfe8_multirun.py`** — measures signal, in the specific
MMFE8(s) a real, quality-selected muon's track actually crosses (author==1,
pT>20 GeV, |eta| in [1.3, 2.7)). Outputs `h_signal_hits` (5D, same idea as
noise but at MMFE8 granularity — an MMFE8 aggregates 8 VMMs, so this counts
0–8 per event, not a strict 0/1) and `h_signal_trials` (4D, no relBCID axis
— same reasoning as noise's trials). This is **raw**, not yet background-
subtracted: it mixes real muon-correlated hits with whatever ambient
noise/cavern background also happens to land in the muon's own sector.

**`art_signal_relbcid_dist_residual_mmfe8_multirun.py`** — measures
signal's *shape*: where, relative to the muon's own track channel
(`dist = art_channel - track_channel`), does a signal-correlated hit land,
and at which relBCID? Background is subtracted **per event**: every hit in
the muon's own sector counts `+1`, every hit in the *same* (layer, MMFE8
index) from *other active sectors this same event* (sector −6 excluded)
counts `-1/n_bg` (n_bg = however many other sectors were active that
event). Output: `h_signal_relbcid_dist_residual`, a 3D histogram `(MMFE8,
relBCID, dist)`.

### 5.2 Fitting: extracting Poisson rates and shapes

This is where raw hit counts become the two things the model actually
needs per cell: a **rate** (how often does a candidate arrive, as a
function of luminosity) and a **shape** (given a candidate arrives, where
does it land).

**Why rate, not occupancy.** A cell's occupancy (fraction of events where
it fired) is bounded at 100% and saturates as more noise piles up — but the
rate that's genuinely linear in luminosity is the underlying, unbounded
Poisson rate `lambda = -ln(1 - occupancy)`. Fitting `lambda` vs. lumi and
only converting back to a probability at evaluation time (`1 - exp(-lambda)`)
is the physically correct thing to do, and it's what the current code does
everywhere.

**`fit_relbcid_rates.py`** has the two core fits, both vectorized weighted-
least-squares in lambda-space, both returning fit *uncertainties* alongside
point estimates:
- `wls_fit_rate_grid` — noise: independent intercept + slope per (VMM,
  relBCID) cell.
- `fixed_slope_rate_grid` — signal: intercept-only, with the slope FIXED to
  noise's own (pooled to MMFE8 granularity). `lambda_signal = A -
  noise_intercept` (`toy_efficiency_inputs.load_signal_rate_grid_v2`) — the
  noise-intercept subtraction is NOT automatic just because the slope is
  fixed; skipping it inflated the fitted signal rate by ~15% in an earlier
  version of this code (caught via cross-validation, §7).

Both were validated against synthetic data with a known ground truth
(`validate_fit_relbcid_rates.py`).

**`toy_efficiency_inputs.py`** has the loaders that turn ROOT histograms
into these fits (`load_noise_rate_grid_v2`, `load_signal_rate_grid_v2`,
`pool_noise_slope_to_mmfe8`) plus the *shape* loaders (`load_noise_channel_shape_v2`,
`load_signal_dist_shape_v2`).

**`build_real_grids_v2.py`** runs all of the above against the real merged
data and caches the result to `real_grids_v2.npz` — every downstream script
just loads this one small file rather than re-fitting from ROOT histograms
every time. **If you rerun any data-collection script, you need to re-run
this to pick up fresh grids.**

### 5.3 The core analytic formula

**`toy_efficiency_core.py`** has the heart of the whole model:
`crossing_success_probability(mmfe8_home, track_channel, target_lumi, ...)`
— the *exact* probability that a hit lands within ±16 channels of a given
crossing's own track channel, given the fitted noise/signal rate grids and
shapes. No sampling.

- For each (VMM, relBCID) cell the ±16 window touches (always 1 or 2 VMMs):
  `lambda_c = lambda_noise(c) + lambda_signal(c)`.
  `P(cell fires AND lands in-window) = (1 - exp(-lambda_c)) * q_c`, where
  `q_c` is each origin's own in-window shape-mass, weighted by its rate
  share of `lambda_c`.
- Different cells are independent (separate hardware readout units), so
  they combine multiplicatively: `P(success) = 1 - product_over_cells(1 -
  P(cell fires in-window))`.

This single function is reused for **both** deliverables: for trigger
efficiency, with real signal+noise grids; for the fake-trigger rate, with
`signal_lambda` forced to all-zero.

`touched_vmms(track_channel, window)` is the small helper that figures out
which VMM(s) a window spans. Validated against literal brute-force Monte
Carlo on deliberately non-uniform synthetic shapes
(`validate_crossing_success_probability.py`).

### 5.4 Stage 1: per-crossing evaluation over real muons

**`toy_efficiency_mmfe8_v2.py`** loops over every real muon track-state
crossing, calls `crossing_success_probability` once per crossing (no
replicas, no randomness), and accumulates:
- `h_num_vmm` / `h_num_eta`: **sum of the per-crossing probabilities** — not
  a count of simulated successes.
- `h_num_sq_vmm` / `h_num_sq_eta`: sum of `p_i^2` — needed for a proper
  sample-variance uncertainty formula (each crossing's `p` is a genuinely
  different real number).
- `h_den_vmm` / `h_den_eta`: plain trial counts.

Two lumi modes: `--target-lumi L` and `--use-own-lumi`.

### 5.5 Cross-validation and Stage 2/3

**`plot_toy_efficiency_crossval.py`** compares Stage 1's `--use-own-lumi`
output against the real, measured efficiency (`accumulate_efficiency.C`'s
output) at the same (sector, layer, eta-block) granularity.

**`toy_mc.py`** is Stage 2: for each real, quality-selected muon, look up
each crossed VMM's fitted efficiency `(p_hat, sigma_p_hat)`, resample
`p ~ Normal(p_hat, sigma_p_hat)` once per muon-VMM pair, draw a Bernoulli
hit per crossing, sum into a "score," and record whether `score >= 4`.

**`plot_toy_mc.py`** / **`plot_toy_mc_dropoff.py`** turn Stage 2's per-muon
score tree into the actual deliverable plots: trigger efficiency maps per
(eta, phi), and the headline "efficiency vs. luminosity" drop-off curve.
**Important gotcha, learned the hard way (§11)**: when summarizing these
per-bin maps into a single headline number, always weight by muon count
(`(scores>=4).mean()` over all muons), never average the per-bin values
unweighted — a real, narrow, low-statistics region (like the sector-
boundary dip in §13) can dominate an unweighted bin-average while being
invisible in the muon-weighted number, and the two can disagree by several
percentage points.

### 5.6 Fake-trigger rate

**`fake_trigger_rate.py`** answers a different question with the *same*
machinery: for each real muon's track-state crossings, what's the exact
probability that noise ALONE produces >=4 in-window coincidences? It calls
`crossing_success_probability` with all-zero `signal_lambda`, then combines
a muon's (up to 16) crossing probabilities via an exact Poisson-binomial DP
(`poisson_binomial_ge_k`) — no sampling anywhere in this script either.

---

## 6. Running the pipeline end-to-end

Rough order (see `docs/MANUAL.md` for a full, copy-pasteable walkthrough and
each script's `--help` for full options):

```bash
# 1. Data collection (Condor) -- run once per run number, for each of the
#    project's 3 training runs (517009, 516999, 516749)
python3 src/art_noise_vmm.py <run>
condor_submit art_noise_vmm_<run>.sub
python3 src/art_noise_vmm.py <run> --merge

python3 src/art_signal_vmm_mmfe8_multirun.py
condor_submit art_signal_vmm_mmfe8_multirun_<tag>.sub
python3 src/art_signal_vmm_mmfe8_multirun.py --merge

python3 src/art_signal_relbcid_dist_residual_mmfe8_multirun.py
condor_submit art_signal_relbcid_dist_residual_mmfe8_multirun_<tag>.sub
python3 src/art_signal_relbcid_dist_residual_mmfe8_multirun.py --merge

python3 src/merge_noise_multirun.py 517009 516999 516749

# 2. Fit the rate/shape grids, cache to real_grids_v2.npz
python3 src/build_real_grids_v2.py

# 3. Stage 1 (Condor) -- extrapolation lumis + own-lumi cross-validation runs
python3 src/toy_efficiency_mmfe8_v2.py 516999 --target-lumi 20000   # + 50000, 75000
python3 src/toy_efficiency_mmfe8_v2.py <run> --use-own-lumi          # for each of the 3 runs
condor_submit ...
python3 src/toy_efficiency_mmfe8_v2.py <run> --merge --tag <tag>

# 4. Cross-validation
python3 src/plot_toy_efficiency_crossval.py <label> --toy-path ... --real-path ...

# 5. Stage 2 + plots
python3 src/toy_mc.py 516999 --toy-eff-path <merged Stage1 lumi file> --out-tag toylumi<L> --n-replicas 20
condor_submit ...
python3 src/toy_mc.py 516999 --merge --out-tag toylumi<L>
python3 src/plot_toy_mc.py ...
python3 src/plot_toy_mc_dropoff.py --input <L>=<toy_mc file> ...

# 6. Fake-trigger rate
python3 src/fake_trigger_rate.py 516999 --lumis 20000,50000,75000
condor_submit ...
python3 src/fake_trigger_rate.py 516999 --merge
python3 src/plot_fake_trigger_rate.py ...

# 7. Error propagation, VMM systematic calibration, algorithm variants --
#    see §10-§13 and docs/MANUAL.md.
```

---

## 7. Known limitations / open work (as of the original 2026-07-29 redesign)

- **Fit-parameter-uncertainty propagation ("Q7") is DONE** for both
  deliverables. `fake_trigger_rigorous_error.py` and
  `stage1_rigorous_error.py` implement a *shared-per-universe*
  perturbation: draw ONE perturbed grid per universe (shared by every
  crossing touching a given cell, correctly capturing the correlation a
  naive independent-per-crossing propagation would undercount), recompute
  the aggregate, repeat 150 times, take std across universes. Both are
  split into 10 Condor jobs of 15 universes each (universes are i.i.d., so
  this is free parallelism). `plot_fake_trigger_rate.py --rigorous-errors
  <npz>` combines this with the existing muon-sample SEM in quadrature.
  **This was, at the time, still missing for the dropoff/trigger-efficiency
  deliverable — see §11, now also done.**
- `noise_occupancy_saturation.py` / `signal_purity_lumi_sweep.py` are
  updated for the current per-relBCID Poisson-rate model. Signal purity is
  `E[signal/(signal+noise) | signal+noise>=1]`, computed exactly via a
  small dynamic-programming convolution.
- A cell with no finite noise/signal fit (thin statistics) is skipped
  entirely from Stage 1 — an inherent limitation, not a bug.
- **Cross-validation is the actual safety net for this whole redesign** —
  if you change anything in the fitting or formula, rerun
  `plot_toy_efficiency_crossval.py` before trusting new numbers.

## 8. Independent validation beyond the standard cross-validation

- **Out-of-sample cross-validation (run 509818)**: never used to fit
  anything, so comparing Stage 1's `--use-own-lumi` output against 509818's
  real measured efficiency is a genuine out-of-sample check. Result:
  +1.15pp mean offset, closely matching the in-sample +0.10pp.
- **Signed pull plot (`plot_toy_efficiency_pull.py`)**: `z = (real_eff -
  toy_eff) / sqrt(sigma_toy^2 + sigma_real^2)` per (sector,layer,eta_block)
  cell.
- **Cluster-based sanity checks, `cluster_poisson_check.py` /
  `cluster_size_check.py`**: compare the fitted rate model against on-track
  MM clusters (`mmOnTrack_*`) rather than ART hits — an independent
  readout path.

## 9. A note on project history

This pipeline has been through more than one architecture. You may see file
names, comments, or an older function (`generate_crossing_success` in
`toy_efficiency_core.py`, still present alongside the current
`crossing_success_probability`) referring to an earlier version that used
literal Monte Carlo sampling rather than the closed-form Poisson-
superposition approach described in §5.3. That earlier version is
superseded but some of its code is deliberately kept around as a
cross-check / historical reference.

**2026-08 update**: this repo (`MMTrigEff`) is a fresh, curated migration
of this project out of a much larger, mixed-purpose working directory
(internally called `coatto/`) that also held several earlier, abandoned
analysis directions (regression surveys, an older v1 fake-rate/toy-
efficiency model, various exploratory timeout/cluster-muon checks) not
brought across. If you're looking for something mentioned in an old commit
message or a stray comment that isn't in this repo, it was very likely one
of those abandoned directions, not something lost by accident.

---

## 10. VMM-level systematic calibration: how much do we trust the model?

Once the model was cross-validated in aggregate (§7-§8), the natural next
question was: how good is it *cell by cell*, not just on average?

**`calibrate_vmm_systematic.py`** answers this directly: take REAL per-VMM
ART-hit efficiency (via `accumulate_efficiency.C`'s `h_num_vmm`/`h_den_vmm`,
added specifically for this purpose) from runs **disjoint from the 3
fitting runs** (the held-out set: 509818, 509399, 516909, 516804, 516714),
restricted to a real-measured-luminosity window [20000,22000] (pooled
across all 5 runs as one bin), and compare it directly against the toy
model's own per-VMM prediction at target-lumi=21000 (the center of that
window), from the SAME 5 runs' own muon crossings. `sigma_systematic =
|real_eff - toy_eff|` per (sector,layer,VMM) cell.

**Result, the single most important finding from this phase of the
project**: `sigma_systematic` is LARGE — mean ≈15pp, median ≈9.5pp, max
≈90.5pp per cell — roughly two orders of magnitude larger than the fit-
parameter uncertainty (§7, ~0.01-0.5pp). **`plot_vmm_systematic_sigma.py`**
visualizes this: the real efficiency map has much more dynamic range
(bright ~90%+ down to dark ~10%) than the toy prediction, which is smoothed/
compressed toward the mean (mostly ~75-85%) almost everywhere — a genuine
**"regression to the mean"** in the model, not a bug (confirmed real by
re-running the identical calibration on the 3 *training* runs themselves —
`--toy-tag train21000` — and finding an almost identical systematic,
meaning this is a fundamental granularity limitation of the toy model, not
a held-out generalization gap).

**Practical consequence**: this systematic, once propagated through to the
final aggregate deliverables (§11), dominates the total error bar by
1-2 orders of magnitude over the fit-parameter uncertainty. The root cause
(why the model's per-cell dynamic range is compressed) was not resolved
in this phase of the project — flagged as follow-up work.

## 11. Propagating the systematic into the final deliverables

Two new scripts, one per deliverable, propagate `vmm_systematic_sigma.npz`
into the final aggregate number, using the exact same shared-per-universe
design as the fit-parameter-uncertainty scripts in §7: draw ONE
`delta ~ Normal(0, sigma_systematic[cell])` per universe, shared by every
crossing touching that cell, add to the FIXED baseline probability, clip to
[0,1], recombine analytically, repeat 150 times (10 Condor jobs × 15).

- **`fake_trigger_systematic_error.py`** mirrors
  `fake_trigger_rigorous_error.py` exactly.
- **`stage1_systematic_error.py`** mirrors `stage1_rigorous_error.py`.
- **`dropoff_rigorous_error_v2.py`** — the dropoff/trigger-efficiency
  deliverable's ORIGINAL fit-parameter-uncertainty script
  (`dropoff_rigorous_error.py`) predated the v2 Poisson-rate redesign and
  used a coarser Monte-Carlo method. This v2 replacement instead reuses
  Stage 1's already-merged `vmm_sigma_fit` (crossing-spread + fit-parameter
  sigma, §7) directly as the per-cell sigma source, combined with the same
  shared-per-universe machinery — analytic, no resimulation.
- **`dropoff_systematic_error.py`** mirrors the above for the systematic.

Both merge scripts from §7 (`merge_fake_trigger_rigorous_error.py`,
`merge_stage1_rigorous_error.py`) are fully generic (same
`lumis`/`a_raw`/`c_raw` → `lumis`/`mean_a`/`sigma_fit_a`/`mean_c`/
`sigma_fit_c` format) and work UNCHANGED on these new scripts' output.

`plot_fake_trigger_rate.py` and `plot_toy_mc_dropoff.py` both take a
`--rigorous-errors` (fit-parameter) and `--systematic-errors` (real-vs-
model) flag, combined with the existing muon-sample SEM in quadrature. As
expected from §10, the systematic dominates: e.g. fake-trigger's A-side
error bar at lumi=20000 went from an invisible ~0.0001% (fit-parameter
only) to ~0.05% once the systematic is included — and the dropoff/trigger-
efficiency deliverable, which previously had **no real error bars at all**
(only an invisible naive per-replica SEM), now has real ones for the first
time.

**A performance note if you extend this further**: the muon-crossing-list
loader this all depends on
(`diag_vmm_reuse_variance.py`'s `read_muons_tree`, a bare per-entry PyROOT
loop) was originally taking ~35-40 minutes per call — the dominant cost of
every script in this section. `dropoff_rigorous_error_v2.py`'s
`load_padded_crossings_fast()` replaces it with a vectorized
`ROOT.RDataFrame(...).AsNumpy(...)` call, ~14x faster, validated to give
byte-identical output on a subset (`validate_fast_muon_loader.py`). If any
new script needs this same muon-crossing list, reuse
`load_padded_crossings_fast()` rather than the original loader.

## 12. Algorithm-variant sensitivity comparison

A natural follow-up question: how sensitive are the two headline
deliverables to the *exact* trigger-algorithm definition (±16-channel
window aside, which stays fixed everywhere)? Three variants were built,
mean-only (no error propagation — that would be a substantial additional
piece of work per variant, deliberately out of scope for this pass):

1. **baseline** — the production algorithm: 11-BC window (relBCID
   [-5,+5]), require ≥4 different layers.
2. **`threshold5`** — same 11-BC window, require ≥5 layers instead of ≥4.
3. **`window8`** — narrower 8-BC window (relBCID [-4,+3], i.e. r-slots
   1-8 of the already-fit 11-slot grid — see §2's r-index convention), same
   ≥4-layer threshold.

Both variants are **pure downstream resummations over already-fit relBCID
slots** — no refit needed, since `real_grids_v2.npz`'s noise/signal grids
already carry an independent fit per relBCID slot.

- **`fake_trigger_rate_variant.py`** computes both variants for the
  fake-trigger deliverable, reusing the already-collected muon crossing
  list and `fake_trigger_rigorous_error.py`'s validated probability/
  Poisson-binomial functions. `threshold5` = same grid, `k=5`; `window8` =
  grid sliced to the 8 relevant r-slots, `k=4` (the underlying function
  already loops `range(grid.shape[-1])`, so slicing the array is
  sufficient — no code change needed in the reused function).
- For the dropoff/trigger-efficiency deliverable, **`threshold5` needed
  ZERO new computation**: `toy_mc.py` stores the raw per-replica score
  before thresholding, and `plot_toy_mc.py`/`plot_toy_mc_dropoff.py` both
  already accept `--threshold` as a plot-time argument. **`window8` DID
  need new computation** — **`dropoff_variant.py`** rebuilds Stage 1's
  per-VMM (p_hat, sigma_crossing) grid restricted to the 8 r-slots (a
  small, separate, parameterized copy of `stage1_rigorous_error.py`'s
  `crossing_prob_from_grids`, kept apart from the validated original), then
  replicates `toy_mc.py`'s own per-muon replica-sampling logic, fully
  vectorized.
- **`build_window8_grids_npz.py`** produces a window8-sliced copy of
  `real_grids_v2.npz` so `signal_purity_lumi_sweep.py` runs UNCHANGED for
  this variant too (its own `n_bc_slot` is derived from the array shape).
- **`plot_dropoff_variant_comparison.py`** / **`plot_fake_trigger_variant_comparison.py`**
  overlay all three variants on one figure per deliverable, for direct
  visual comparison.

**Result**: both narrowing the window and raising the layer threshold
substantially cut the fake-trigger rate (baseline sits well above both
variants at every luminosity), and similarly reduce trigger efficiency —
raising the threshold to 5 is the stronger lever at high luminosity.

## 13. Real-vs-toy score comparison, and a real hardware finding

To go beyond per-VMM efficiency (§10) and compare the toy model against
real data at the SAME granularity as the final deliverable (a real muon's
full multi-layer score, not a single crossing's match probability),
**`accumulate_real_score.C`** was built: it extends
`accumulate_efficiency.C`'s already-validated per-crossing ART-hit-matching
logic, but groups by muon (via `MuonLink`) instead of filling per-cell
histograms immediately, so each qualifying real muon gets ONE row
(`score`, `eta`, `phi`) — the exact real-data analogue of `toy_mc.py`'s own
output tree, so `plot_toy_mc.py` works UNCHANGED on it.

Run on the 3 training runs, pooled, restricted to real-measured luminosity
[20000,22000] (matching the toy model's target-lumi=20000 prediction) via
`write_allowed_lbs.py` (a small helper that writes the qualifying LB list
per run, reused as an event-level filter inside the C++ macro).

**Gotcha, corrected mid-investigation**: the FIRST comparison (real 90.0%
A-side vs toy 92.7%) used `plot_toy_mc.py`'s own printed "mean trigger
efficiency across bins" diagnostic — an UNWEIGHTED average over spatial
(eta,phi) bins, which gets dragged down disproportionately by a real,
narrow, low-statistics region (the sector-boundary dip below). Recomputed
properly (muon-weighted, i.e. actual fraction of muons with score>=4): real
A-side efficiency and mean score are actually slightly *higher* than the
toy model's on A-side, consistent with §10's finding that the model
UNDER-estimates efficiency for the majority of individual cells (the mean
per-cell systematic mixing over- and under-estimates in a way that doesn't
simplify to a single sign at the aggregate level). **Always use the
muon-weighted number, never the unweighted bin-average, for a headline
comparison** — see the gotcha note in §5.5 too.

### The sector-boundary finding

Plotting the real per-muon trigger efficiency finely in phi revealed a
clean, periodic, ~16-fold dip (down to ~65-85% from a ~1.0 baseline) —
right where sector boundaries fall. This was investigated with
**`diag_edge_channel_efficiency.C`** (a per-crossing diagnostic, channel +
layer + muon eta/phi + matched, same event/muon selection as
`accumulate_real_score.C`) in two stages:

1. **Layer stratification** (X vs U/V strips, §2): the dip is essentially
   IDENTICAL in depth and shape between X and U/V layers, ruling out a
   stereo-strip channel-mapping artifact (which would predict a much
   deeper or exclusive dip in U/V) — this is a genuine hardware/geometric
   effect common to all 8 layers, not an algorithmic bug in how crossings
   from two sectors get pooled.
2. **Large vs small sector stratification** (§2): a much sharper picture.
   Binning each crossing relative to its OWN sector's empirical phi center
   (via circular mean — necessary because large and small sectors overlap
   in phi, so a single global `phi mod (2π/16)` grid doesn't align
   consistently for both types) shows the dip is almost entirely a
   **small-sector phenomenon**: small sectors have a higher mid-chamber
   plateau (~83-84%) but fall sharply to ~52-60% right at their edges;
   large sectors stay essentially flat (~74-77%) across their *entire*
   angular range, with no meaningful edge dip. This is consistent with
   large sectors having wider true mechanical/angular coverage than their
   nominal 1/16 slice (their real edges sit further from the nominal
   boundary), while small sectors have a sharper, more exposed true edge.
   It also explains why the pooled two-sector trigger efficiency doesn't
   collapse as hard as a naive "two exposed edges" picture would suggest:
   a muon near a small sector's weak edge often still gets good coverage
   from the overlapping large sector next to it.

**Not yet done**: root-causing exactly why large sectors have a lower but
flatter baseline while small sectors have a higher but edge-vulnerable
one — flagged as follow-up work, not resolved in this phase.
