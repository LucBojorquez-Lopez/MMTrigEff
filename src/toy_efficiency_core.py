#!/usr/bin/env python3
"""
Core per-crossing ART-hit generative model for the lumi-extrapolated toy MC
efficiency estimate -- pure functions, no ROOT/NTUP I/O, so this can be unit
tested standalone before being wired into a real event loop.

Model (one call = one muon track-state crossing, i.e. one (sector, layer,
home-MMFE8) cell with a specific track-state channel):
  - Noise and signal are two INDEPENDENT origins. For each origin, draw a
    COUNT of how many of the 8 VMMs x 11 relBCID slots (=88 cells) of the
    home MMFE8 get a hit this crossing: k ~ Binomial(88, p), where p is the
    origin's per-cell rate (noise: WLS-extrapolated at the target lumi;
    signal: the constant muon_excess fraction).
  - Each of the k hits for a given origin is then placed independently:
      noise:  VMM chosen uniformly among the home MMFE8's 8 VMMs, channel
              WITHIN that VMM drawn from noise's channel-position shape,
              relBCID drawn from noise's relBCID shape (factorised, not
              joint -- noise's within-VMM position and timing are treated
              as independent).
      signal: (relBCID, dist-from-track) drawn JOINTLY from that MMFE8's
              own background-subtracted residual shape; the resulting
              absolute channel is track_channel + dist, which CAN fall
              outside the home MMFE8 (even outside this layer's channel
              range) -- fine, because the only thing the absolute channel
              is used for downstream is (a) which (VMM, relBCID) cell it
              occupies and (b) the +-16-channel success check.
  - Collision resolution: since a real (VMM, relBCID) cell can hold AT MOST
    one ART hit, whenever more than one draw lands in the exact same
    (VMM, relBCID) cell, only ONE survives, chosen uniformly at random
    among the candidates; the rest are discarded as if they never
    happened. This applies to noise-vs-noise, noise-vs-signal, AND is the
    mechanism that suppresses genuine signal hits when an independent
    noise draw happens to steal the same slot -- it is what makes the
    combined efficiency come out BELOW the naive independent-additive
    expectation (real inter-origin interference, not a modelling bug).
  - Signal-vs-signal is DELIBERATELY EXCLUDED from this competition,
    unlike noise-vs-noise: noise represents multiple independent physical
    background sources that genuinely could coincide on the same cell, but
    a single muon's own k_signal candidate hits are drawn from a shape
    ALREADY EMPIRICALLY FIT to the real, observed (i.e. already
    post-hardware-collision) muon_excess rate -- there is no second,
    separate "competing process" for a lone muon's own hits to lose to.
    Letting k_signal draws self-collide (as an early version of this model
    did, by simply appending every draw to `cells` alongside noise) would
    silently suppress the simulated signal-only rate BELOW the measured
    muon_excess even at p_noise=0, which is internally inconsistent: with
    noise off, the simulation should reproduce the measured rate exactly,
    not undershoot it via a self-competition effect the measurement never
    modelled in the first place. So each signal draw that lands on a cell
    already claimed by an EARLIER signal draw THIS crossing is resampled
    (not appended to compete) -- signal candidates only ever compete with
    noise, never with each other. (A related, separate approximation this
    does NOT correct: muon_excess itself, being measured from real hardware
    data, already reflects whatever noise happened to be present at the
    ORIGINAL measurement luminosity stealing some real signal hits --
    meaning muon_excess is a slight underestimate of the true candidate
    rate. Not fixed here; would require deconvolving with the measurement
    lumi's own p_noise.)
  - Success: does any SURVIVING hit (either origin, any relBCID) land
    within +-CHANNEL_WINDOW channels of the track state's own channel?
    (matches accumulate_efficiency.C's channel_window=16 default exactly;
    relBCID is NOT restricted in the success check itself -- only in which
    relBCID slots this generative model can ever populate in the first
    place, since noise/signal statistics were built from the 11 in-time
    slots only).

Channels are always integers (the real detector has discrete strips), so
all position/relBCID sampling below draws from DISCRETE empirical shapes
(histograms), not continuous fits.

--------------------------------------------------------------------------
ANALYTIC REPLACEMENT (added during the Poisson-rate redesign, see project
memory): `crossing_success_probability` below computes the SAME success
probability as `generate_crossing_success` above, EXACTLY (no sampling,
zero MC noise), by modelling noise and signal as independent Poisson-rate
processes per (VMM, relBCID) cell rather than a fixed-count-then-scatter
Binomial draw. It supersedes `generate_crossing_success` once the new
per-relBCID rate grids (art_noise_vmm.py / art_signal_vmm_mmfe8_multirun.py,
both extended with a relBCID axis) are fitted; the old MC function is kept
for now as a cross-check / until Stage 1 is officially switched over.

Derivation: for cell c = (vmm, relbcid), let lambda_noise(c) and
lambda_signal(c) be the two origins' independent Poisson candidate rates at
that EXACT cell (already lumi-extrapolated for noise; a fixed measured
value for signal). lambda_c = lambda_noise(c) + lambda_signal(c). A real
(VMM, relBCID) cell reports AT MOST one hit per event; by the standard
Poisson-superposition/colouring argument (already validated elsewhere in
this project, e.g. signal_purity_lumi_sweep.py's --validate mode, for a
handful of competing "types" -- it generalises to any number of colours,
here (type, channel) pairs jointly), the reported hit's (type, channel),
GIVEN that cell fired, is EXACTLY distributed as the Categorical over all
(type, channel) pairs weighted by their own rate. So:
  P(cell c fires AND its reported channel is in-window)
    = (1 - exp(-lambda_c)) * q_c
  q_c = [ lambda_noise(c) * f_noise_win(c) + lambda_signal(c) * f_signal_win(c) ]
        / lambda_c
where f_TYPE_win(c) is the fraction of that type's own channel-position
shape (restricted to cell c's 64-channel VMM) that falls inside the
+-window range. This is NOT the same as naively treating "in-window
candidates" as their own thinned Poisson sub-process and exponentiating
directly (that ignores that an out-of-window candidate can WIN the cell's
one-report slot over an in-window candidate that also arrived, discarding
it) -- q_c correctly accounts for that loss, and the two formulas only
coincide in the low-occupancy limit.
Different (VMM, relBCID) cells are independent (disjoint hardware readout
units), so the events "cell c reports an in-window hit" combine
multiplicatively across every cell the +-window spans:
  P(success) = 1 - prod_c [ 1 - (1 - exp(-lambda_c)) * q_c ]

Noise's rate/shape are naturally per-VMM (art_noise_vmm.py's h_noise_hits
is already at VMM granularity). Signal's rate is per-MMFE8 (aggregated
over its 8 VMMs, since art_signal_vmm_mmfe8_multirun.py's matching
criterion is same-MMFE8, not same-VMM) and its shape is a dist-from-track
PMF indexed by the CROSSING's own home MMFE8 (not by whichever VMM a
candidate lands in -- dist is already relative to track_channel, so it
naturally covers spillover into a neighbouring VMM/MMFE8 without needing a
"which shape" decision). Splitting signal's per-MMFE8 aggregate rate into a
specific VMM's share is itself an exact Poisson-thinning operation:
lambda_signal(vmm, r) = signal_lambda[mmfe8_home, r] * (fraction of that
(mmfe8_home, r) dist-shape whose implied absolute channel falls in vmm's
64-channel range).
"""

import numpy as np

N_VMM_PER_MMFE8 = 8
N_BC_SLOT       = 11
N_CELLS         = N_VMM_PER_MMFE8 * N_BC_SLOT   # 88
CH_PER_VMM      = 64
CH_PER_LAYER    = 8192
CHANNEL_WINDOW  = 16
BCID_LO, BCID_HI = -5, 5


def pmf_from_counts(counts, floor_at_zero=True):
    """counts: 1D or 2D array of (possibly float, possibly slightly negative
    pre-clip) bin contents. Returns a normalised probability mass function
    (same shape, sums to 1). Raises if the total is <= 0 after flooring --
    caller must supply a fallback shape in that case (e.g. a pooled one)."""
    c = np.clip(counts, 0.0, None) if floor_at_zero else np.asarray(counts, dtype=np.float64)
    total = c.sum()
    if total <= 0:
        raise ValueError("pmf_from_counts: non-positive total, no usable shape")
    return c / total


def sample_1d(pmf, values, rng, size):
    """Discrete inverse-transform sampling: pmf and values are 1D, same
    length. Returns `size` draws from `values`."""
    idx = rng.choice(len(pmf), size=size, p=pmf)
    return values[idx]


def sample_2d(pmf_2d, row_values, col_values, rng, size):
    """pmf_2d: shape (n_rows, n_cols), sums to 1. Returns (row_vals, col_vals),
    each length `size`, drawn jointly from the flattened 2D pmf."""
    flat = pmf_2d.ravel()
    idx  = rng.choice(flat.size, size=size, p=flat)
    i_row, i_col = np.unravel_index(idx, pmf_2d.shape)
    return row_values[i_row], col_values[i_col]


def generate_crossing_success(mmfe8_home, track_channel, p_noise, p_signal,
                              noise_ch_pmf, noise_relbcid_pmf,
                              signal_2d_pmf, relbcid_values, dist_values,
                              rng):
    """One simulated trial for one track-state crossing. Returns bool success.

    mmfe8_home:    home MMFE8 index (0-15) within this layer's 128 VMMs
    track_channel: track state's own GLOBAL channel in this layer (0-8191)
    p_noise, p_signal: per-CELL probabilities (already extrapolated/estimated),
                   i.e. the same units as occupancy = hits/(trials*11*8)
    noise_ch_pmf:  length-64 pmf over channel-within-VMM (0-63)
    noise_relbcid_pmf: length-11 pmf over relBCID (values given by relbcid_values)
    signal_2d_pmf: shape (11, N_DIST_BINS) pmf, joint (relBCID, dist)
    relbcid_values: length-11 array, the integer relBCID each pmf column/row represents
    dist_values:   length-N_DIST_BINS array, the integer dist each pmf column represents
    """
    k_noise  = rng.binomial(N_CELLS, p_noise)
    k_signal = rng.binomial(N_CELLS, p_signal)

    cells = {}   # (vmm_global, bcid) -> list of candidate absolute channels

    if k_noise > 0:
        vmm_local     = rng.integers(0, N_VMM_PER_MMFE8, size=k_noise)
        ch_within_vmm = sample_1d(noise_ch_pmf, np.arange(CH_PER_VMM), rng, k_noise)
        bcids         = sample_1d(noise_relbcid_pmf, relbcid_values, rng, k_noise)
        vmm_global    = mmfe8_home * N_VMM_PER_MMFE8 + vmm_local
        abs_ch        = vmm_global * CH_PER_VMM + ch_within_vmm
        for j in range(k_noise):
            a = int(abs_ch[j])
            if a < 0 or a >= CH_PER_LAYER:
                continue
            key = (int(vmm_global[j]), int(bcids[j]))
            cells.setdefault(key, []).append(a)

    if k_signal > 0:
        used_cells_signal = set()   # signal must not self-collide -- see module docstring
        n_done = 0
        attempts = 0
        max_attempts = (k_signal + 10) * 30   # generous cap, should essentially never bind
        while n_done < k_signal and attempts < max_attempts:
            attempts += 1
            rel_arr, dist_arr = sample_2d(signal_2d_pmf, relbcid_values, dist_values, rng, 1)
            rel_val, dist_val = int(rel_arr[0]), int(dist_arr[0])
            a = track_channel + dist_val
            if a < 0 or a >= CH_PER_LAYER:
                n_done += 1   # genuine out-of-layer candidate: discarded, not resampled
                continue
            vmm_global = a // CH_PER_VMM
            key = (vmm_global, rel_val)
            if key in used_cells_signal:
                continue   # collided with an earlier signal draw THIS crossing: resample
            used_cells_signal.add(key)
            cells.setdefault(key, []).append(a)
            n_done += 1

    for key, candidates in cells.items():
        winner = candidates[0] if len(candidates) == 1 else candidates[rng.integers(0, len(candidates))]
        if abs(winner - track_channel) <= CHANNEL_WINDOW:
            return True
    return False


# ── Analytic replacement (Poisson-rate redesign) ────────────────────────────────

def touched_vmms(track_channel, window=CHANNEL_WINDOW):
    """Global VMM indices (0-127) whose 64-channel range overlaps
    [track_channel-window, track_channel+window], clipped to a valid layer.
    +-16 spans at most 33 channels, less than one VMM's width (64), so this
    is always exactly 1 or 2 VMMs -- never more."""
    lo = max(0, track_channel - window)
    hi = min(CH_PER_LAYER - 1, track_channel + window)
    return list(range(lo // CH_PER_VMM, hi // CH_PER_VMM + 1))


def _mass_in_range(pmf, values, lo, hi):
    """Sum of pmf over the subset of `values` in [lo, hi] inclusive. 0 if
    the range is empty (lo > hi)."""
    if hi < lo:
        return 0.0
    return float(pmf[(values >= lo) & (values <= hi)].sum())


def crossing_success_probability(mmfe8_home, track_channel, target_lumi,
                                  noise_intercept, noise_slope, noise_ch_pmf,
                                  signal_lambda, signal_dist_pmf, dist_values,
                                  window=CHANNEL_WINDOW):
    """Exact P(any surviving hit lands within +-window channels of
    track_channel) -- analytic, zero sampling noise. See module docstring
    for the Poisson-superposition + Categorical-winner derivation.

    mmfe8_home:      home MMFE8 index (0-15)
    track_channel:   track state's own GLOBAL channel in this layer (0-8191)
    target_lumi:     lumi to extrapolate noise's rate to
    noise_intercept, noise_slope: (N_VMM, N_BC_SLOT) arrays, per-(VMM,relBCID)
                     WLS fit of lambda_noise vs lumi (already in rate space,
                     i.e. lambda = -ln(1-occupancy), NOT occupancy itself)
    noise_ch_pmf:    (N_VMM, CH_PER_VMM) array, channel-within-VMM shape,
                     assumed relBCID-independent (one shape per VMM)
    signal_lambda:   (N_MMFE8, N_BC_SLOT) array, fixed (lumi-independent)
                     per-(MMFE8,relBCID) aggregate rate (already
                     background-subtracted via Poisson superposition)
    signal_dist_pmf: (N_MMFE8, N_BC_SLOT, N_DIST) array, dist-from-track
                     shape, one per (MMFE8,relBCID) -- each (mmfe8,r) slice
                     normalised to 1 on its own
    dist_values:     (N_DIST,) integer array, the dist value each
                     signal_dist_pmf[...,:] column represents
    """
    n_bc_slot = noise_intercept.shape[1]
    lo_win, hi_win = track_channel - window, track_channel + window

    prob_no_hit = 1.0
    for vmm in touched_vmms(track_channel, window):
        vmm_lo, vmm_hi = vmm * CH_PER_VMM, vmm * CH_PER_VMM + CH_PER_VMM - 1

        local_win_lo = max(0, lo_win - vmm_lo)
        local_win_hi = min(CH_PER_VMM - 1, hi_win - vmm_lo)
        f_noise_win = _mass_in_range(noise_ch_pmf[vmm], np.arange(CH_PER_VMM),
                                      local_win_lo, local_win_hi)

        # dist range spanning this VMM, and its intersection with the window,
        # both relative to track_channel (dist = abs_channel - track_channel)
        d_lo, d_hi = vmm_lo - track_channel, vmm_hi - track_channel
        d_win_lo   = max(d_lo, lo_win - track_channel)
        d_win_hi   = min(d_hi, hi_win - track_channel)

        for r in range(n_bc_slot):
            lam_noise = max(0.0, noise_intercept[vmm, r] + noise_slope[vmm, r] * target_lumi)

            pmf_r = signal_dist_pmf[mmfe8_home, r]
            f_signal_vmm = _mass_in_range(pmf_r, dist_values, d_lo, d_hi)
            f_signal_win = _mass_in_range(pmf_r, dist_values, d_win_lo, d_win_hi)
            lam_signal_agg = signal_lambda[mmfe8_home, r]
            lam_signal_vmm = lam_signal_agg * f_signal_vmm

            lam_total = lam_noise + lam_signal_vmm
            if lam_total <= 0.0:
                continue

            mu_win = lam_noise * f_noise_win + lam_signal_agg * f_signal_win
            q_c = mu_win / lam_total
            p_cell_in_window = (1.0 - np.exp(-lam_total)) * q_c
            prob_no_hit *= (1.0 - p_cell_in_window)

    return 1.0 - prob_no_hit


def expected_count_in_window(mmfe8_home, track_channel, target_lumi,
                             noise_intercept, noise_slope, noise_ch_pmf,
                             signal_lambda, signal_dist_pmf, dist_values,
                             window=CHANNEL_WINDOW):
    """Expected NUMBER of Poisson noise+signal candidates within +-window
    of track_channel -- i.e. sum(mu_win) across every touched cell, NOT
    converted through the (1-exp(-lambda)) "at least one hit" transform.
    Used to compare our rate model against an independent RAW-hit-count
    observable (on-track cluster strip activations, which are NOT limited
    to "at most one per cell" the way a reported ART hit is -- see
    cluster_poisson_check.py) via a Poisson goodness-of-fit test, rather
    than against the ART-hit occupancy crossing_success_probability models.
    Same arguments as crossing_success_probability."""
    lo_win, hi_win = track_channel - window, track_channel + window
    n_bc_slot = noise_intercept.shape[1]
    total = 0.0

    for vmm in touched_vmms(track_channel, window):
        vmm_lo, vmm_hi = vmm * CH_PER_VMM, vmm * CH_PER_VMM + CH_PER_VMM - 1

        local_win_lo = max(0, lo_win - vmm_lo)
        local_win_hi = min(CH_PER_VMM - 1, hi_win - vmm_lo)
        f_noise_win = _mass_in_range(noise_ch_pmf[vmm], np.arange(CH_PER_VMM),
                                      local_win_lo, local_win_hi)

        d_lo, d_hi = vmm_lo - track_channel, vmm_hi - track_channel
        d_win_lo   = max(d_lo, lo_win - track_channel)
        d_win_hi   = min(d_hi, hi_win - track_channel)

        for r in range(n_bc_slot):
            lam_noise = max(0.0, noise_intercept[vmm, r] + noise_slope[vmm, r] * target_lumi)
            pmf_r = signal_dist_pmf[mmfe8_home, r]
            f_signal_win = _mass_in_range(pmf_r, dist_values, d_win_lo, d_win_hi)
            lam_signal_agg = signal_lambda[mmfe8_home, r]
            total += lam_noise * f_noise_win + lam_signal_agg * f_signal_win

    return total
