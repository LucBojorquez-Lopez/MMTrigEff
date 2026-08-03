# Command log

A curated, chronological log of the actual commands/invocations used to
build this pipeline's deliverables, for the scripts that migrated into this
repo. Unlike `docs/MANUAL.md` (generic usage), this file records the
*specific* run numbers, lumi points, and Condor cluster patterns actually
used, as a concrete reference. This is a fresh log for `MMTrigEff` — the
original `coatto/command.txt` was last touched 2026-07-23, well before the
Poisson-rate redesign and everything in ONBOARDING.md §10-§13, so it isn't
reused here.

Runs used throughout: **training/fitting** 517009, 516999, 516749;
**held-out** 509818, 509399, 516909, 516804, 516714.

## Data collection (per training run, repeat for 517009/516999/516749)

```bash
python3 src/art_noise_vmm.py 516999
condor_submit art_noise_vmm_516999.sub
python3 src/art_noise_vmm.py 516999 --merge

python3 src/art_signal_vmm_mmfe8_multirun.py
condor_submit art_signal_vmm_mmfe8_multirun_517009_516999_516749.sub
python3 src/art_signal_vmm_mmfe8_multirun.py --merge

python3 src/art_signal_relbcid_dist_residual_mmfe8_multirun.py
condor_submit art_signal_relbcid_dist_residual_mmfe8_multirun_517009_516999_516749.sub
python3 src/art_signal_relbcid_dist_residual_mmfe8_multirun.py --merge

python3 src/merge_noise_multirun.py 517009 516999 516749

python3 src/build_real_grids_v2.py --out real_grids_v2.npz
```

## Stage 1 + Stage 2 (target lumis 20000/50000/75000, run 516999)

```bash
for L in 20000 50000 75000; do
    python3 src/toy_efficiency_mmfe8_v2.py 516999 --target-lumi $L
    condor_submit toy_efficiency_mmfe8_v2_516999_lumi${L}.sub
    python3 src/toy_efficiency_mmfe8_v2.py 516999 --merge --tag lumi${L}

    python3 src/toy_mc.py 516999 \
        --toy-eff-path /eos/user/l/lbojorqu/mmtrigstudies/coatto/toy_efficiency_mmfe8_v2_516999_lumi${L}.root \
        --out-tag toylumi${L}_v2 --n-replicas 20
    condor_submit toy_mc_516999_toylumi${L}_v2.sub
    python3 src/toy_mc.py 516999 --merge --out-tag toylumi${L}_v2
done

python3 src/plot_toy_mc.py --file /eos/.../toy_mc_toylumi20000_v2.root --out-dir plots_toy_mc/toylumi20000_v2
python3 src/plot_toy_mc_dropoff.py \
    --input 20000=/eos/.../toy_mc_toylumi20000_v2.root \
    --input 50000=/eos/.../toy_mc_toylumi50000_v2.root \
    --input 75000=/eos/.../toy_mc_toylumi75000_v2.root
```

## Fake-trigger rate

```bash
python3 src/fake_trigger_rate.py 516999 --lumis 20000,50000,75000
condor_submit fake_trigger_rate_516999.sub
python3 src/fake_trigger_rate.py 516999 --merge
python3 src/plot_fake_trigger_rate.py --file fake_trigger_rate_516999.root
```

## Fit-parameter uncertainty (Q7), 150 universes / 10 Condor jobs each

```bash
python3 src/fake_trigger_rigorous_error.py --validate   # PASS before trusting
condor_submit condor-generated fake_trigger_rigorous_error.sub  # 10 jobs x 15 universes
python3 src/merge_fake_trigger_rigorous_error.py \
    --parts "fake_trigger_rigorous_error_516999_part*.npz" \
    --out fake_trigger_rigorous_error_516999.npz

python3 src/stage1_rigorous_error.py --validate
condor_submit condor-generated stage1_rigorous_error.sub
python3 src/merge_stage1_rigorous_error.py \
    --parts "stage1_rigorous_error_20000_part*.npz" \
    --out stage1_rigorous_error_20000.npz
# repeat merge for 50000/75000/own

python3 src/dropoff_rigorous_error_v2.py --validate
condor_submit condor/dropoff_rigorous_error_v2.sub
python3 src/merge_fake_trigger_rigorous_error.py \
    --parts "dropoff_rigorous_error_v2_516999_part*.npz" \
    --out dropoff_rigorous_error_v2_516999.npz
```

## VMM systematic calibration

```bash
# Held-out efficiency rebuild (per held-out run, with the VMM histogram
# and eta/BC/timeout cuts matching the toy comparison):
python3 src/make_efficiency_submit.py 509818 --min-relbcid -5 --max-relbcid 5 \
    --timeout --engines --eta-lo 1.5 --eta-hi 2.5
condor_submit efficiency_509818.sub
hadd -f efficiency_509818.root partial_eff_509818/efficiency_509818_*.root
# repeat for 509399, 516909, 516804, 516714

# Held-out Stage 1 rebuild at target-lumi=21000:
python3 src/toy_efficiency_mmfe8_v2.py 509818 --target-lumi 21000 --tag heldout21000
condor_submit ...
python3 src/toy_efficiency_mmfe8_v2.py 509818 --merge --tag heldout21000
# repeat for the other 4 held-out runs

python3 src/calibrate_vmm_systematic.py \
    --runs 509818 509399 516909 516804 516714 \
    --toy-tag heldout21000 --out vmm_systematic_sigma.npz
python3 src/plot_vmm_systematic_sigma.py --file vmm_systematic_sigma.npz --out-dir plots_vmm_systematic

# Repeated on the 3 TRAINING runs to check in-sample vs out-of-sample:
python3 src/calibrate_vmm_systematic.py \
    --runs 516749 516999 517009 --toy-tag train21000 --out vmm_systematic_sigma_TRAINING.npz
python3 src/plot_vmm_systematic_sigma.py --file vmm_systematic_sigma_TRAINING.npz --out-dir plots_vmm_systematic_TRAINING
```

## Systematic error propagation into the final deliverables

```bash
python3 src/fake_trigger_systematic_error.py --validate
condor_submit condor-generated fake_trigger_systematic_error.sub   # 10 x 15
python3 src/merge_fake_trigger_rigorous_error.py \
    --parts "fake_trigger_systematic_error_516999_part*.npz" \
    --out fake_trigger_systematic_error_516999.npz

python3 src/stage1_systematic_error.py --validate
condor_submit condor-generated stage1_systematic_error.sub
python3 src/merge_stage1_rigorous_error.py --parts "stage1_systematic_error_20000_part*.npz" --out stage1_systematic_error_20000.npz
# repeat for 50000/75000/own

python3 src/dropoff_systematic_error.py --validate
condor_submit condor/dropoff_systematic_error.sub
python3 src/merge_fake_trigger_rigorous_error.py \
    --parts "dropoff_systematic_error_516999_part*.npz" \
    --out dropoff_systematic_error_516999.npz

# Final plots with corrected error bars:
python3 src/plot_fake_trigger_rate.py \
    --rigorous-errors fake_trigger_rigorous_error_516999.npz \
    --systematic-errors fake_trigger_systematic_error_516999.npz

python3 src/plot_toy_mc_dropoff.py --input 20000=... --input 50000=... --input 75000=... \
    --rigorous-errors dropoff_rigorous_error_v2_516999.npz \
    --systematic-errors dropoff_systematic_error_516999.npz \
    --out dropoff_vs_lumi_v2.png
```

## Algorithm variants (threshold5 / window8)

```bash
python3 src/fake_trigger_rate_variant.py --variants threshold5,window8
python3 src/plot_fake_trigger_rate.py --file fake_trigger_rate_516999_threshold5.root
python3 src/plot_fake_trigger_rate_ratio.py --file fake_trigger_rate_516999_threshold5.root
# repeat for window8

python3 src/plot_toy_mc.py --file toy_mc_toylumi20000_v2.root --threshold 5 --out-dir plots_toy_mc/toylumi20000_threshold5
python3 src/plot_toy_mc_dropoff.py --input ... --threshold 5 --out dropoff_vs_lumi_v2_threshold5.png

python3 src/dropoff_variant.py --lumis 20000,50000,75000   # window8, Condor (single job, all 3 lumis)
python3 src/plot_toy_mc.py --file toy_mc_toylumi20000_window8.root --out-dir plots_toy_mc/toylumi20000_window8

python3 src/build_window8_grids_npz.py
python3 src/signal_purity_lumi_sweep.py --grids-path real_grids_v2_window8.npz --out plots_noise_saturation/signal_purity_vs_lumi_window8.png

python3 src/plot_dropoff_variant_comparison.py
python3 src/plot_fake_trigger_variant_comparison.py
```

## Real-vs-toy score comparison + sector-boundary diagnostic

```bash
python3 src/write_allowed_lbs.py 516749 516999 517009 --lumi-lo 20000 --lumi-hi 22000

for run in 516749 516999 517009; do
    python3 src/make_real_score_submit.py $run --lumi-lo 20000 --lumi-hi 22000
    condor_submit real_score_${run}.sub
    python3 src/make_real_score_submit.py $run --merge --lumi-lo 20000 --lumi-hi 22000
done
hadd -f real_score_pooled_20000_22000.root real_score_{516749,516999,517009}.root
python3 src/plot_toy_mc.py --file real_score_pooled_20000_22000.root --out-dir plots_toy_mc/real_20000_22000

for run in 516749 516999 517009; do
    python3 src/make_diag_edge_submit.py $run --lumi-lo 20000 --lumi-hi 22000
    condor_submit diag_edge_${run}.sub
    python3 src/make_diag_edge_submit.py $run --merge --lumi-lo 20000 --lumi-hi 22000
done
# then analyze diag_edge_{run}.root's "crossings" tree with RDataFrame,
# stratifying by layer (X vs U/V) and by sector (large vs small, binned
# relative to each sector's own empirical phi center) -- see ONBOARDING §13
```
