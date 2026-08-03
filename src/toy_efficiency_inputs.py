#!/usr/bin/env python3
"""
Loads and prepares all the rate/shape inputs the toy-MC generative model
(toy_efficiency_core.py) needs: noise's WLS-extrapolatable rate, signal's
constant muon_excess rate, signal's per-MMFE8 2D (relBCID, dist) shape, and
noise's channel-position / relBCID shapes.

Reuses the exact fitting logic already validated in
plot_signal_residual_mmfe8.py (imported directly, not reimplemented) so the
toy MC's rate estimates are guaranteed identical to what that script plots.
"""

import os
import warnings

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import plot_signal_residual_mmfe8 as resid
import fit_relbcid_rates as frr

N_SECTORS = resid.N_SECTORS
N_LAYERS  = resid.N_LAYERS
N_MMFE8   = resid.N_MMFE8
N_VMM     = resid.N_VMM
VMM_PER_MMFE8 = resid.VMM_PER_MMFE8
N_BC_SLOT = resid.N_BC_SLOT
N_LUMI_BINS = resid.N_LUMI_BINS
LUMI_LO, LUMI_HI, BIN_W = resid.LUMI_LO, resid.LUMI_HI, resid.BIN_W

CH_PER_MMFE8 = 512
N_DIST_BINS  = 2 * (CH_PER_MMFE8 - 1) + 1   # 1023
DIST_LO, DIST_HI = -(CH_PER_MMFE8 - 0.5), CH_PER_MMFE8 - 0.5
RELBCID_VALUES = np.arange(-5, 6)           # 11 integer values
DIST_VALUES    = np.arange(-(CH_PER_MMFE8 - 1), CH_PER_MMFE8)   # 1023 integer values

# Minimum net (clipped) hits an MMFE8's OWN residual shape needs before it's
# trusted on its own; below this, fall back to the all-MMFE8-combined shape.
MIN_NET_HITS_FOR_OWN_SHAPE = 2000


def load_noise_signal_grids(noise_path, signal_path, min_trials=10, min_points=1):
    """Returns (intercept_noise, slope_noise, muon_excess), each shape
    (N_SECTORS, N_LAYERS, N_MMFE8) -- IDENTICAL computation to
    plot_signal_residual_mmfe8.py's main(). intercept_noise/slope_noise are
    in percent-per-lumi-unit units (the noise occupancy WLS fit); muon_excess
    is in percent, assumed constant vs luminosity."""
    rn = ROOT.TFile.Open(noise_path)
    if not rn or rn.IsZombie():
        raise RuntimeError(f"cannot open {noise_path}")
    h_n_hits    = rn.Get("h_noise_hits")
    h_n_hits_sq = rn.Get("h_noise_hits_sq")
    h_n_trials  = rn.Get("h_noise_trials")
    if not h_n_hits or not h_n_hits_sq or not h_n_trials:
        raise RuntimeError("h_noise_hits / h_noise_hits_sq / h_noise_trials not found")

    n_hits    = resid.thn_to_array(h_n_hits,    (N_SECTORS, N_LAYERS, resid.N_VMM, N_LUMI_BINS))
    n_hits_sq = resid.thn_to_array(h_n_hits_sq, (N_SECTORS, N_LAYERS, resid.N_VMM, N_LUMI_BINS))
    n_trials  = resid.thn_to_array(h_n_trials,  (N_SECTORS, N_LUMI_BINS))
    rn.Close()

    rs = ROOT.TFile.Open(signal_path)
    if not rs or rs.IsZombie():
        raise RuntimeError(f"cannot open {signal_path}")
    h_s_hits   = rs.Get("h_signal_hits")
    h_s_trials = rs.Get("h_signal_trials")
    if not h_s_hits or not h_s_trials:
        raise RuntimeError("h_signal_hits / h_signal_trials not found")
    s_hits   = resid.thn_to_array(h_s_hits,   (N_SECTORS, N_LAYERS, N_MMFE8, N_LUMI_BINS))
    s_trials = resid.thn_to_array(h_s_trials, (N_SECTORS, N_LAYERS, N_MMFE8, N_LUMI_BINS))
    rs.Close()

    n_hits_mmfe8    = resid.pool_to_mmfe8(n_hits)
    n_hits_sq_mmfe8 = resid.pool_to_mmfe8(n_hits_sq)

    bin_centres = LUMI_LO + (np.arange(N_LUMI_BINS) + 0.5) * BIN_W

    intercept_noise, slope_noise = resid.wls_fit_grid_noise_mmfe8(
        n_hits_mmfe8, n_hits_sq_mmfe8, n_trials, bin_centres, min_trials)

    residual_intercept, n_fit = resid.fixed_slope_residual_grid_signal_mmfe8(
        s_hits, s_trials, slope_noise, bin_centres, min_trials, min_points)

    muon_excess = residual_intercept - intercept_noise
    return intercept_noise, slope_noise, muon_excess


def noise_rate_at_lumi(intercept_noise, slope_noise, lumi):
    """Per-cell (per-VMM-per-BC-slot) probability at the given luminosity,
    from the WLS fit (both in percent) -- clipped to [0, 1] since a linear
    extrapolation far outside the fitted range could otherwise go negative
    or exceed 100%. Returns a (N_SECTORS, N_LAYERS, N_MMFE8) array of
    probabilities (NOT percent)."""
    pct = intercept_noise + slope_noise * lumi
    return np.clip(pct, 0.0, 100.0) / 100.0


def signal_rate_grid(muon_excess):
    """Constant vs luminosity by construction. Returns a
    (N_SECTORS, N_LAYERS, N_MMFE8) array of probabilities (NOT percent),
    clipped to [0, 1] (muon_excess is occasionally slightly negative for a
    poorly-fit cell -- floored to 0, meaning 'no detectable muon signal
    contribution for this cell', rather than propagating a negative rate)."""
    return np.clip(muon_excess, 0.0, 100.0) / 100.0


def load_residual_shapes(residual_path, min_net_hits=MIN_NET_HITS_FOR_OWN_SHAPE):
    """Returns (pmf_by_mmfe8, used_pooled_fallback), where pmf_by_mmfe8 is a
    dict {mmfe8_index: (11, N_DIST_BINS) normalised pmf}, and
    used_pooled_fallback is a dict {mmfe8_index: bool} recording which
    MMFE8s fell back to the all-MMFE8-combined shape for insufficient own
    statistics (net clipped hits < min_net_hits)."""
    rf = ROOT.TFile.Open(residual_path)
    if not rf or rf.IsZombie():
        raise RuntimeError(f"cannot open {residual_path}")
    h = rf.Get("h_signal_relbcid_dist_residual")
    if not h:
        raise RuntimeError("h_signal_relbcid_dist_residual not found")

    def proj(mmfe8_range):
        h.GetAxis(0).SetRange(*mmfe8_range)
        p = h.Projection(2, 1)
        arr = np.empty((11, N_DIST_BINS), dtype=np.float64)
        for i in range(11):
            for j in range(N_DIST_BINS):
                arr[i, j] = p.GetBinContent(i + 1, j + 1)
        h.GetAxis(0).SetRange(0, 0)
        return arr

    pooled_raw = proj((0, 0))
    pooled_clipped = np.clip(pooled_raw, 0.0, None)
    if pooled_clipped.sum() <= 0:
        raise RuntimeError("all-MMFE8-combined residual has zero (or negative) net -- no usable shape at all")
    pooled_pmf = pooled_clipped / pooled_clipped.sum()

    pmf_by_mmfe8 = {}
    used_pooled_fallback = {}
    for m in range(N_MMFE8):
        raw = proj((m + 1, m + 1))
        clipped = np.clip(raw, 0.0, None)
        net = clipped.sum()
        if net < min_net_hits:
            pmf_by_mmfe8[m] = pooled_pmf
            used_pooled_fallback[m] = True
        else:
            pmf_by_mmfe8[m] = clipped / net
            used_pooled_fallback[m] = False

    rf.Close()
    return pmf_by_mmfe8, used_pooled_fallback


MIN_NET_HITS_FOR_OWN_NOISE_SHAPE = 2000   # same fallback threshold as load_residual_shapes


def load_noise_shapes(noise_path, min_net_hits=MIN_NET_HITS_FOR_OWN_NOISE_SHAPE):
    """Returns (noise_ch_pmf_by_mmfe8, noise_relbcid_pmf_by_mmfe8,
    used_pooled_fallback): the first two are dicts {mmfe8_index: normalised
    pmf} (length-64 and length-11 respectively), read from h_noise_channel_pos
    / h_noise_relbcid's MMFE8 axis (added after diag_noise_shape_by_mmfe8.py
    found the channel-position shape varies substantially by MMFE8 -- and
    the relBCID shape a little -- so a single universal shape for the whole
    detector was not a good enough approximation to keep). Falls back to the
    all-MMFE8-pooled shape for any MMFE8 with net hits below min_net_hits,
    same convention as load_residual_shapes."""
    rf = ROOT.TFile.Open(noise_path)
    if not rf or rf.IsZombie():
        raise RuntimeError(f"cannot open {noise_path}")
    h_ch  = rf.Get("h_noise_channel_pos")
    h_rel = rf.Get("h_noise_relbcid")
    if not h_ch or not h_rel:
        raise RuntimeError("h_noise_channel_pos / h_noise_relbcid not found")

    def proj(h, n_bins, mmfe8_range):
        h.GetAxis(0).SetRange(*mmfe8_range)
        p = h.Projection(1)
        arr = np.array([p.GetBinContent(i + 1) for i in range(n_bins)], dtype=np.float64)
        h.GetAxis(0).SetRange(0, 0)
        return arr

    pooled_ch  = np.clip(proj(h_ch,  64, (0, 0)), 0.0, None)
    pooled_rel = np.clip(proj(h_rel, 11, (0, 0)), 0.0, None)
    if pooled_ch.sum() <= 0 or pooled_rel.sum() <= 0:
        raise RuntimeError("h_noise_channel_pos / h_noise_relbcid has zero total -- no usable shape")
    pooled_ch_pmf  = pooled_ch / pooled_ch.sum()
    pooled_rel_pmf = pooled_rel / pooled_rel.sum()

    noise_ch_pmf_by_mmfe8, noise_relbcid_pmf_by_mmfe8, used_pooled_fallback = {}, {}, {}
    for m in range(N_MMFE8):
        ch_counts  = np.clip(proj(h_ch,  64, (m + 1, m + 1)), 0.0, None)
        rel_counts = np.clip(proj(h_rel, 11, (m + 1, m + 1)), 0.0, None)
        net = min(ch_counts.sum(), rel_counts.sum())
        if net < min_net_hits:
            noise_ch_pmf_by_mmfe8[m]     = pooled_ch_pmf
            noise_relbcid_pmf_by_mmfe8[m] = pooled_rel_pmf
            used_pooled_fallback[m] = True
        else:
            noise_ch_pmf_by_mmfe8[m]      = ch_counts / ch_counts.sum()
            noise_relbcid_pmf_by_mmfe8[m] = rel_counts / rel_counts.sum()
            used_pooled_fallback[m] = False

    rf.Close()
    return noise_ch_pmf_by_mmfe8, noise_relbcid_pmf_by_mmfe8, used_pooled_fallback


# ── Poisson-rate redesign (v2) -- per-relBCID rate + shape loaders ──────────────
# See project memory / fit_relbcid_rates.py / toy_efficiency_core.py's
# crossing_success_probability docstring for the full design. These
# supersede load_noise_signal_grids / load_noise_shapes above once Stage 1
# is officially switched over; kept separate (not merged into the old
# functions) so the old MC path stays available as a cross-check until then.

def load_noise_rate_grid_v2(noise_path, min_trials=10, min_points=3):
    """Per-(sector, layer, VMM, relBCID) noise rate fit in lambda-space
    (lambda = -ln(1-occupancy)), NOT pooled to MMFE8 (ample stats at native
    VMM granularity -- unlike the old aggregate-over-11-slots fit, which
    pooled to MMFE8 mainly for consistency with signal, not necessity).
    Returns (intercept, slope, sigma_intercept, sigma_slope), each shape
    (N_SECTORS, N_LAYERS, N_VMM, N_BC_SLOT)."""
    rn = ROOT.TFile.Open(noise_path)
    if not rn or rn.IsZombie():
        raise RuntimeError(f"cannot open {noise_path}")
    h_hits   = rn.Get("h_noise_hits")
    h_trials = rn.Get("h_noise_trials")
    if not h_hits or not h_trials:
        raise RuntimeError("h_noise_hits / h_noise_trials not found")
    hits   = resid.thn_to_array(h_hits,   (N_SECTORS, N_LAYERS, N_VMM, N_BC_SLOT, N_LUMI_BINS))
    trials = resid.thn_to_array(h_trials, (N_SECTORS, N_LUMI_BINS))
    rn.Close()

    trials_b = trials[:, None, None, None, :]   # broadcast: sector,layer,vmm,r,lb
    with np.errstate(divide="ignore", invalid="ignore"):
        occ       = hits / trials_b
        sigma_occ = np.sqrt(np.clip(occ * (1.0 - occ), 0.0, None) / trials_b)
    valid = np.broadcast_to(trials_b >= min_trials, hits.shape)

    bin_centres = LUMI_LO + (np.arange(N_LUMI_BINS) + 0.5) * BIN_W
    return frr.wls_fit_rate_grid(occ, sigma_occ, valid, bin_centres, min_points)


def _pool_to_mmfe8_mean(arr_vmm):
    """(N_SECTORS, N_LAYERS, N_VMM, N_BC_SLOT) -> (N_SECTORS, N_LAYERS,
    N_MMFE8, N_BC_SLOT): MEAN (not sum -- these are rates, not counts) of
    each MMFE8's 8 VMMs. NaN-safe (nanmean): a cell is only NaN if ALL 8 of
    its VMMs failed to fit."""
    s = arr_vmm.shape
    grouped = arr_vmm.reshape(s[0], s[1], N_MMFE8, VMM_PER_MMFE8, s[3])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(grouped, axis=3)


def pool_noise_slope_to_mmfe8(slope_vmm):
    """Used as signal's fixed slope (Q4) -- signal's rate is only measured
    at MMFE8 granularity, so needs noise's per-VMM slope reduced to the
    same granularity. See _pool_to_mmfe8_mean."""
    return _pool_to_mmfe8_mean(slope_vmm)


def pool_noise_intercept_to_mmfe8(intercept_vmm):
    """Used to background-subtract signal's INTERCEPT (see
    load_signal_rate_grid_v2) -- same pooling as pool_noise_slope_to_mmfe8,
    kept as a separate function only for a clearer call site."""
    return _pool_to_mmfe8_mean(intercept_vmm)


def load_signal_rate_grid_v2(signal_path, noise_intercept_mmfe8, noise_slope_mmfe8,
                             min_trials=10, min_points=1):
    """Per-(sector, layer, MMFE8, relBCID) signal AGGREGATE rate (summed
    over the MMFE8's 8 VMMs) -- fixed-slope fit of the RAW (mixed
    signal+background) signal-sector occupancy using noise_slope_mmfe8
    (from pool_noise_slope_to_mmfe8), so the fit only needs to find ONE
    remaining parameter, the intercept A = lambda_total_raw(L=0) =
    lambda_noise(L=0) + lambda_signal = noise_intercept_mmfe8 + lambda_signal
    (Poisson superposition: independent rates simply add). The regression's
    FIXED SLOPE removes noise's LUMI-DEPENDENT trend automatically, but the
    fitted intercept A still includes noise's own L=0 baseline
    (noise_intercept_mmfe8) mixed in -- that must be explicitly subtracted
    to isolate lambda_signal, exactly mirroring the old (pre-redesign)
    model's `muon_excess = residual_intercept - intercept_noise` (see
    plot_signal_residual_mmfe8.py). An earlier version of this function
    forgot this subtraction, which inflated the fitted signal rate by
    noise's own L=0 baseline (empirically ~15% relative on real data,
    confirmed by cross-checking against the historical muon_excess
    reference: 2.5-2.6% before this fix, ~2.15% after, matching the
    pre-redesign ~2.17% almost exactly) -- see project memory for the
    diagnosis.

    noise_intercept_mmfe8/noise_slope_mmfe8: from pool_noise_intercept_to_mmfe8
    / pool_noise_slope_to_mmfe8 (both pooled to N_MMFE8 granularity).
    Multiplied by VMM_PER_MMFE8 at the end to convert the average-per-VMM
    fit into the AGGREGATE rate crossing_success_probability's
    signal_lambda argument expects.
    Returns (signal_lambda_agg, sigma_signal_lambda_agg), each shape
    (N_SECTORS, N_LAYERS, N_MMFE8, N_BC_SLOT)."""
    rs = ROOT.TFile.Open(signal_path)
    if not rs or rs.IsZombie():
        raise RuntimeError(f"cannot open {signal_path}")
    h_hits   = rs.Get("h_signal_hits")
    h_trials = rs.Get("h_signal_trials")
    if not h_hits or not h_trials:
        raise RuntimeError("h_signal_hits / h_signal_trials not found")
    hits   = resid.thn_to_array(h_hits,   (N_SECTORS, N_LAYERS, N_MMFE8, N_BC_SLOT, N_LUMI_BINS))
    trials = resid.thn_to_array(h_trials, (N_SECTORS, N_LAYERS, N_MMFE8, N_LUMI_BINS))
    rs.Close()

    trials_b = trials[:, :, :, None, :]          # broadcast: sector,layer,mmfe8,r,lb
    N = trials_b * VMM_PER_MMFE8                 # average-per-VMM normalisation
    with np.errstate(divide="ignore", invalid="ignore"):
        occ       = hits / N
        sigma_occ = np.sqrt(np.clip(occ * (1.0 - occ), 0.0, None) / N)
    valid = np.broadcast_to((trials_b >= min_trials) & (N >= 1), hits.shape)

    bin_centres = LUMI_LO + (np.arange(N_LUMI_BINS) + 0.5) * BIN_W
    fitted_intercept_avg_per_vmm, sigma_avg_per_vmm = frr.fixed_slope_rate_grid(
        occ, sigma_occ, noise_slope_mmfe8, valid, bin_centres, min_points)

    # floored at 0, same convention as the old signal_rate_grid() -- a
    # slightly-negative fit (poorly-constrained cell) means "no detectable
    # muon signal contribution", not a real negative rate.
    lam_signal_avg_per_vmm = np.clip(fitted_intercept_avg_per_vmm - noise_intercept_mmfe8, 0.0, None)
    return VMM_PER_MMFE8 * lam_signal_avg_per_vmm, VMM_PER_MMFE8 * sigma_avg_per_vmm


MIN_NET_HITS_FOR_OWN_NOISE_SHAPE_V2 = 2000


def load_noise_channel_shape_v2(noise_path, min_net_hits=MIN_NET_HITS_FOR_OWN_NOISE_SHAPE_V2):
    """Per-VMM (0-127) channel-position shape -- finer than the old
    per-MMFE8 pooling (Q3: noise's channel shape is worth resolving at full
    VMM granularity; ample stats make this easy). relBCID-independent by
    assumption (relBCID is now a rate axis, not a shape axis -- see
    art_noise_vmm.py / project memory). Pooled-fallback to the
    all-VMM-combined shape for any VMM with net hits below min_net_hits.
    Returns (noise_ch_pmf, used_pooled_fallback): shapes (N_VMM, 64) and
    (N_VMM,) bool."""
    rf = ROOT.TFile.Open(noise_path)
    if not rf or rf.IsZombie():
        raise RuntimeError(f"cannot open {noise_path}")
    h = rf.Get("h_noise_channel_pos")
    if not h:
        raise RuntimeError("h_noise_channel_pos not found")

    def proj(vmm_range):
        h.GetAxis(0).SetRange(*vmm_range)
        p = h.Projection(1)
        arr = np.array([p.GetBinContent(i + 1) for i in range(64)], dtype=np.float64)
        h.GetAxis(0).SetRange(0, 0)
        return arr

    pooled = np.clip(proj((0, 0)), 0.0, None)
    if pooled.sum() <= 0:
        raise RuntimeError("h_noise_channel_pos has zero total -- no usable shape")
    pooled_pmf = pooled / pooled.sum()

    noise_ch_pmf = np.empty((N_VMM, 64))
    used_pooled_fallback = np.zeros(N_VMM, dtype=bool)
    for v in range(N_VMM):
        counts = np.clip(proj((v + 1, v + 1)), 0.0, None)
        if counts.sum() < min_net_hits:
            noise_ch_pmf[v] = pooled_pmf
            used_pooled_fallback[v] = True
        else:
            noise_ch_pmf[v] = counts / counts.sum()
    rf.Close()
    return noise_ch_pmf, used_pooled_fallback


def load_signal_dist_shape_v2(residual_path, min_net_hits_own=200,
                               min_net_hits_mmfe8=MIN_NET_HITS_FOR_OWN_SHAPE):
    """Per-(MMFE8, relBCID) dist-from-track shape (176 total -- Q1/Q3: no
    more joint 2D (relBCID,dist) shape, relBCID is a rate axis now, dist is
    a pure 1D shape that DOES depend on relBCID for signal, unlike noise).
    Reuses the EXISTING, unmodified h_signal_relbcid_dist_residual (no code
    or data change was needed for that file -- see project memory).

    Three-level fallback per (m, r), since splitting by relBCID thins stats
    ~11x versus the old per-MMFE8-only shape:
      0: own (m, r) slice, if net clipped hits >= min_net_hits_own
      1: else that MMFE8's own shape pooled over ALL relBCID
      2: else the fully-pooled (all-MMFE8, all-relBCID) shape

    Returns (dist_pmf, fallback_level): dist_pmf shape
    (N_MMFE8, N_BC_SLOT, N_DIST_BINS); fallback_level shape
    (N_MMFE8, N_BC_SLOT) int (0/1/2 as above).
    """
    rf = ROOT.TFile.Open(residual_path)
    if not rf or rf.IsZombie():
        raise RuntimeError(f"cannot open {residual_path}")
    h = rf.Get("h_signal_relbcid_dist_residual")
    if not h:
        raise RuntimeError("h_signal_relbcid_dist_residual not found")

    def proj_1d(mmfe8_range, relbcid_range):
        h.GetAxis(0).SetRange(*mmfe8_range)
        h.GetAxis(1).SetRange(*relbcid_range)
        p = h.Projection(2)
        arr = np.array([p.GetBinContent(i + 1) for i in range(N_DIST_BINS)], dtype=np.float64)
        h.GetAxis(0).SetRange(0, 0)
        h.GetAxis(1).SetRange(0, 0)
        return arr

    fully_pooled = np.clip(proj_1d((0, 0), (0, 0)), 0.0, None)
    if fully_pooled.sum() <= 0:
        raise RuntimeError("h_signal_relbcid_dist_residual has zero total -- no usable shape at all")
    fully_pooled_pmf = fully_pooled / fully_pooled.sum()

    dist_pmf = np.empty((N_MMFE8, N_BC_SLOT, N_DIST_BINS))
    fallback_level = np.zeros((N_MMFE8, N_BC_SLOT), dtype=int)
    for m in range(N_MMFE8):
        mmfe8_pooled = np.clip(proj_1d((m + 1, m + 1), (0, 0)), 0.0, None)
        mmfe8_net = mmfe8_pooled.sum()
        mmfe8_pooled_pmf = (mmfe8_pooled / mmfe8_net) if mmfe8_net > 0 else fully_pooled_pmf
        for r in range(N_BC_SLOT):
            own = np.clip(proj_1d((m + 1, m + 1), (r + 1, r + 1)), 0.0, None)
            net = own.sum()
            if net >= min_net_hits_own:
                dist_pmf[m, r] = own / net
                fallback_level[m, r] = 0
            elif mmfe8_net >= min_net_hits_mmfe8:
                dist_pmf[m, r] = mmfe8_pooled_pmf
                fallback_level[m, r] = 1
            else:
                dist_pmf[m, r] = fully_pooled_pmf
                fallback_level[m, r] = 2
    rf.Close()
    return dist_pmf, fallback_level
