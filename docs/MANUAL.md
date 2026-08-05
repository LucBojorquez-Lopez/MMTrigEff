# Instructions Manual

A practical, copy-pasteable walkthrough for running this pipeline. Read
`docs/ONBOARDING.md` first for the *why*; this document is the *how*.

---

## 0. One-time setup

```bash
source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh
export PBEAST_SERVER_HTTPS_PROXY="atlasgw.cern.ch:3128"
```

You'll also need a valid grid proxy for EOS/XRootD access from Condor
worker nodes:

```bash
voms-proxy-init -voms atlas -out /afs/cern.ch/user/l/lbojorqu/private/x509up -valid 168:00
```

**Submitting Condor jobs from this EOS-hosted clone needs one extra,
easy-to-forget step.** CERN's standard batch schedds reject submit files
that reference `/eos` paths at all (executable, log, output, error) —
`condor_submit` fails immediately with `"Standard batch schedds cannot
use /eos paths directly within the submit file."` Load the EosSubmit
module *in the same shell*, before calling `condor_submit`, every time:

```bash
module load lxbatch/eossubmit
condor_submit condor/whatever.sub
```

This routes you to a schedd that allows it — and note it's a *different*
schedd than your default one, so `condor_q`/`condor_history` also need
the module loaded in that same shell to find your job; otherwise they
silently query your default schedd and look empty even though the job
is queued/running fine. (The schedd name is in the job's own log file's
first line, `Job submitted from host: ...alias=<schedd>.cern.ch...` — use
`condor_q -name <schedd>` as an alternative to reloading the module.)

Two things confirmed by an
end-to-end test job from this repo (`condor/test_eos.sh` /
`test_eos.sub`, since removed): the x509 proxy can stay on AFS even
though everything else is on EOS (it's a credential reference, not a
transferred job file), and the log file must use only `$(ClusterID)`,
never `$(ProcID)`, in its filename (the existing convention below
already does this — output/error can keep both). After the job
completes there's a brief (a few seconds) EOS metadata-sync lag before
the transferred-back `.out`/`.err` files are `stat`-able — harmless, but
don't assume a job failed just because the log files look momentarily
inaccessible right after `condor_q` shows it's gone.

**This repo's working copy lives on EOS**
(`/eos/user/l/lbojorqu/mmtrigstudies/MMTrigEff/`), not AFS — code and data
sit side by side under one directory, cloned there specifically so you can
`cd` into one place and have everything (including the merged ROOT/npz
outputs, in `data/`) already present. Every script computes its own
`COATTO_DIR` from `__file__` and derives `EOS_DATA_DIR`/`CONDOR_DIR` as
siblings of that (`os.path.join(os.path.dirname(COATTO_DIR), "data")` /
`"condor"`) — there is no hardcoded absolute path left anywhere in `src/`
or `condor/`, so the whole repo is relocatable: clone it anywhere and it
works, no path edits needed. (An older clone of this same repo, without
`data/`, may still exist on AFS at
`/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/` — that one predates
this EOS move and is not the one to work from; git-wise the two are just
independent clones of the same history, nothing syncs between them
automatically.)

`data/` itself is `.gitignore`'d (see the repo's `.gitignore` —
`*.root`/`*.npz`/`*.sub`/`logs_*/`) — it holds real outputs, not code, so
it's never meant to be pushed to GitHub (see ONBOARDING.md's note on why:
GitHub has a hard 100MB-per-file limit and several of these ROOT files
already exceed it).

## 1. Repo layout

```
MMTrigEff/                (on EOS: /eos/user/l/lbojorqu/mmtrigstudies/MMTrigEff/)
├── src/     all Python + C++ pipeline code, plus small reference data
│            (lumi_{run}.csv, Condor input file-lists) that scripts
│            read relative to their own directory
├── data/    merged ROOT/npz outputs (gitignored) -- real_grids_v2.npz,
│            per-run efficiency/toy_mc/fake_trigger_rate files, etc.
│            Not present for a fresh clone -- either copy it from an
│            existing working copy, or regenerate via docs/COMMANDS.md.
├── condor/  run_*.sh wrapper scripts (each one sources the tdaq env and
│            invokes one script/macro from src/ with positional args) --
│            .sub submit files themselves are generated at runtime by the
│            matching make_*_submit.py / each script's own --submit-file
│            mode, not committed
└── docs/    this manual, the onboarding overview, and the command log
```

### File map (by role, matching naming prefixes)

| Prefix / name | Role |
|---|---|
| `art_*.py` | Data collection from real NTUP files (Condor) |
| `toy_efficiency_*.py`, `fit_relbcid_rates.py`, `build_real_grids_v2.py` | Fitting + Stage 1 |
| `toy_mc.py`, `fake_trigger_rate.py` | Stage 2 / fake-trigger core |
| `*_rigorous_error.py` | Fit-parameter-uncertainty (Q7) propagation |
| `*_systematic_error.py`, `calibrate_vmm_systematic.py` | Real-vs-model systematic calibration + propagation |
| `*_variant.py`, `build_window8_grids_npz.py` | Algorithm-variant comparison (§12 of ONBOARDING) |
| `accumulate_real_score.C`, `diag_edge_channel_efficiency.C` | Real-data score extraction + sector-boundary diagnostic (§13) |
| `plot_*.py` | Every deliverable plot |
| `merge_*.py`, `make_*_submit.py` | Condor output merging / submit-file generation |
| `validate_*.py` | Correctness checks against synthetic ground truth |
| `cluster_*.py` | Independent on-track-cluster validation (§8) |

## 2. Condor conventions used throughout this project

- **`module load lxbatch/eossubmit` before every `condor_submit` call**
  from this repo (see §0) — required because the submit files reference
  `/eos` paths throughout.
- TDAQ setup line + `PBEAST_SERVER_HTTPS_PROXY` (see §0) at the top of
  every `run_*.sh` wrapper.
- `+JobFlavour = "longlunch"` (2 hours) for data-collection/diagnostic
  jobs, `"tomorrow"` for the heavier error-propagation jobs — NOT
  `+MaxRuntime`.
- Always `use_x509userproxy = true` and `x509userproxy =
  /afs/cern.ch/user/l/lbojorqu/private/x509up` for EOS/XRootD access.
- Log naming: `$(ClusterID).$(ProcID).out` / `.err`, main log
  `condor_$(ClusterID).log`.
- **No inline `#` comments on submit-file value lines** — they cause parse
  errors; put comments on their own line.
- Output/merged files go to `data/`; submit files, per-file partial
  outputs, and logs stay alongside the code in `src/`/`condor/`, matching
  how `make_*_submit.py` writes them — everything lives under this one
  EOS-hosted repo now, no AFS/EOS split to keep track of.
- **Job splitting only helps when the split-off compute is the
  bottleneck.** The original Q7 error-propagation batches (fit-parameter +
  systematic, §11 of ONBOARDING) are compute-bound (Poisson-binomial over
  tens of millions of rows) — splitting 150 universes into 10×15 jobs is
  free parallelism there. It does NOT help for a job whose dominant cost
  is a FIXED, non-parallelizable load (e.g. reading a multi-million-row
  muon-crossing file) — splitting further there just multiplies the same
  fixed cost across more jobs for zero wall-clock benefit. Diagnose which
  regime you're in before reflexively adding more jobs.
- **`hadd`/`TFileMerger` write their target file incrementally** — a file
  existing on disk is NOT proof the merge finished. Only trust an actual
  process-completion signal (exit code, a printed "Saved" line) before
  reading a freshly-merged file; reading one mid-write triggers ROOT's
  "probably not closed, trying to recover" and can silently lose keys.
- **Local (non-Condor) background processes on lxplus die when the SSH
  session ends** unless systemd lingering is enabled *on that specific
  node* (`loginctl enable-linger`, and lxplus round-robins you to a
  different node each login, so this isn't a durable fix). Default to
  Condor for anything expected to run more than a few minutes.

## 3. Worked examples

### 3.1 Trigger efficiency (baseline algorithm)

```bash
# Stage 1 at each target lumi (repeat per lumi, and once with --use-own-lumi
# per run for cross-validation)
python3 src/toy_efficiency_mmfe8_v2.py 516999 --target-lumi 20000
condor_submit toy_efficiency_mmfe8_v2_516999_lumi20000.sub
python3 src/toy_efficiency_mmfe8_v2.py 516999 --merge --tag lumi20000

# Stage 2
python3 src/toy_mc.py 516999 \
    --toy-eff-path data/toy_efficiency_mmfe8_v2_516999_lumi20000.root \
    --out-tag toylumi20000_v2 --n-replicas 20
condor_submit toy_mc_516999_toylumi20000_v2.sub
python3 src/toy_mc.py 516999 --merge --out-tag toylumi20000_v2

# Plots
python3 src/plot_toy_mc.py --file data/toy_mc_toylumi20000_v2.root --out-dir plots_toy_mc/toylumi20000_v2
python3 src/plot_toy_mc_dropoff.py \
    --input 20000=data/toy_mc_toylumi20000_v2.root \
    --input 50000=data/toy_mc_toylumi50000_v2.root \
    --input 75000=data/toy_mc_toylumi75000_v2.root
```

### 3.2 Fake-trigger rate

```bash
python3 src/fake_trigger_rate.py 516999 --lumis 20000,50000,75000
condor_submit fake_trigger_rate_516999.sub
python3 src/fake_trigger_rate.py 516999 --merge
python3 src/plot_fake_trigger_rate.py --file data/fake_trigger_rate_516999.root
```

### 3.3 VMM systematic calibration (real-vs-model, held-out runs)

Requires, per held-out run: a real efficiency rebuild with the VMM
histogram enabled (`--min-relbcid -5 --max-relbcid 5 --timeout --engines
--eta-lo 1.5 --eta-hi 2.5`, via `accumulate_efficiency.C`/`condor/run_efficiency.sh`)
and a Stage 1 rebuild at `--target-lumi 21000 --tag heldout21000`:

```bash
python3 src/calibrate_vmm_systematic.py \
    --runs 509818 509399 516909 516804 516714 \
    --toy-tag heldout21000 --out vmm_systematic_sigma.npz
python3 src/plot_vmm_systematic_sigma.py --file vmm_systematic_sigma.npz \
    --out-dir plots_vmm_systematic
```

Repeat with `--runs 516749 516999 517009 --toy-tag train21000` to check
whether a finding is a genuine generalization gap or shows up in-sample
too (see §10 of ONBOARDING).

### 3.4 Corrected error bars (fit-parameter ⊕ systematic)

```bash
# Fit-parameter (Q7) -- 150 universes, 10 Condor jobs of 15
condor_submit condor/... # fake_trigger_rigorous_error / stage1_rigorous_error / dropoff_rigorous_error_v2
python3 src/merge_fake_trigger_rigorous_error.py --parts "fake_trigger_rigorous_error_*_part*.npz" --out fake_trigger_rigorous_error_516999.npz

# Systematic -- same pattern, same merge script (fully generic)
condor_submit condor/... # fake_trigger_systematic_error / stage1_systematic_error / dropoff_systematic_error
python3 src/merge_fake_trigger_rigorous_error.py --parts "fake_trigger_systematic_error_*_part*.npz" --out fake_trigger_systematic_error_516999.npz

# Combine both into the final plot
python3 src/plot_fake_trigger_rate.py \
    --rigorous-errors fake_trigger_rigorous_error_516999.npz \
    --systematic-errors fake_trigger_systematic_error_516999.npz
```

Always run each new `*_error.py` script's `--validate` mode first
(sigma=0 must reproduce the unperturbed baseline exactly) before trusting
it on real data.

### 3.5 Algorithm variants (threshold5 / window8)

```bash
# Fake-trigger: both variants in one local pass (reuses the already-
# collected muon crossing list once)
python3 src/fake_trigger_rate_variant.py --variants threshold5,window8

# Dropoff threshold5: zero new computation, just replot with --threshold 5
python3 src/plot_toy_mc_dropoff.py --input ... --threshold 5 --out dropoff_vs_lumi_v2_threshold5.png

# Dropoff window8: needs the window8-restricted grid, run on Condor
# (see condor/run_dropoff_variant.sh)
condor_submit condor/dropoff_variant.sub   # generated by hand, see the script's own --help

# window8 signal purity: slice the grids first, then run unchanged
python3 src/build_window8_grids_npz.py
python3 src/signal_purity_lumi_sweep.py --grids-path real_grids_v2_window8.npz --out signal_purity_vs_lumi_window8.png

# Overlay all 3 variants
python3 src/plot_dropoff_variant_comparison.py
python3 src/plot_fake_trigger_variant_comparison.py
```

### 3.6 Real-vs-toy score comparison + sector-boundary diagnostic

```bash
# Generate the LB allow-list per run (real-measured lumi in [20000,22000])
python3 src/write_allowed_lbs.py 516749 516999 517009 --lumi-lo 20000 --lumi-hi 22000

# Per-muon real score extraction (Condor, one job per NTUP file per run)
# see condor/run_accumulate_real_score.sh; reuses efficiency_{run}_files.txt
python3 src/make_real_score_submit.py 516999 --lumi-lo 20000 --lumi-hi 22000
condor_submit real_score_516999.sub
python3 src/make_real_score_submit.py 516999 --merge --lumi-lo 20000 --lumi-hi 22000
# pool the 3 runs, then treat exactly like a toy_mc.py output file
hadd -f real_score_pooled_20000_22000.root real_score_{516749,516999,517009}.root
python3 src/plot_toy_mc.py --file real_score_pooled_20000_22000.root --out-dir plots_toy_mc/real_20000_22000

# Sector-boundary diagnostic (per-crossing channel/layer/phi/matched)
python3 src/make_diag_edge_submit.py 516999 --lumi-lo 20000 --lumi-hi 22000
condor_submit diag_edge_516999.sub
python3 src/make_diag_edge_submit.py 516999 --merge --lumi-lo 20000 --lumi-hi 22000
# then analyze diag_edge_{run}.root's "crossings" tree directly with
# RDataFrame -- see §13 of ONBOARDING for the large/small-sector method
# (bin each crossing relative to its OWN sector's empirical phi center,
# not a fixed global grid, since sectors overlap and large/small sectors
# have different true widths)
```

## 4. Common pitfalls (all encountered and fixed during this project)

- **Muon-weighted vs. unweighted bin-average**: always report `(scores >=
  threshold).mean()` over all qualifying muons for a headline number.
  `plot_toy_mc.py`'s own printed "mean trigger efficiency across bins" is
  an unweighted average over spatial bins and can disagree with the
  correct number by several percentage points if any bin is both
  low-efficiency and low-statistics (see §13 of ONBOARDING).
  `overall_trigger_eff()` in `plot_toy_mc_dropoff.py` does this correctly.
- **NaN-to-zero convention**: uncalibrated (NaN) cells in
  `real_grids_v2.npz` must be `np.nan_to_num(..., nan=0.0)`'d before use in
  `crossing_prob_from_grid`/`crossing_prob_from_grids` — those functions
  have no isfinite guard of their own.
- **A slow per-entry PyROOT `TTree` loop over a multi-million-row file with
  variable-length (RVec/leaflist) branches** is very likely NOT
  fundamentally slow — reach for `ROOT.RDataFrame(...).AsNumpy(...)` first
  (measured ~14x speedup on this project's own muon-crossing loader; see
  §11 of ONBOARDING).
- **Absolute paths in Condor `arguments`**: always pass file paths as
  absolute, not relative — Condor jobs run in a different working
  directory with no access to a bare relative filename.
