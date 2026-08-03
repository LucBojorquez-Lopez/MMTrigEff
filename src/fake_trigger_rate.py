#!/usr/bin/env python3
"""
Fake-trigger rate: probability that pure ELECTRICAL+CAVERN NOISE (no real
muon signal at all) alone produces >=4 in-window ART-hit coincidences along
a real muon's track path, at a hypothetical high luminosity -- i.e. the
rate at which the MM trigger would fire on a road that was never a real
muon.

Design (per explicit user correction of an earlier two-stage idea -- build
a noise-only per-VMM "efficiency" map via --zero-signal, then feed it
through toy_mc.py -- rejected as an unnecessary extra layer of pooling): a
single DIRECT per-muon calculation, no VMM-efficiency-map intermediate.

For each real muon (default run 516999) and each of its track-state
crossings (up to 16, from sector overlaps -- looped over ALL of them, not
deduplicated by layer, exactly as the trigger-efficiency toy MC does), we
want P(>=1 noise-only ART hit within +-CHANNEL_WINDOW of that crossing's
own track channel) at a target lumi. **CHANNEL_WINDOW=16, the SAME window
as the efficiency check** -- an earlier version of this script used 32,
described at the time as "twice the efficiency check's window, per
explicit request"; that was a repeated typo, not a real design choice (the
user: "I keep writing +-32 when I mean +-16. It's always +-16!"), so the
whole "spills across an MMFE8 boundary" motivation for a separate
`touched_mmfe8s` helper was solving a problem that (mostly) wasn't there --
see below, it's now handled anyway, just via a simpler, shared mechanism.

Reuses toy_efficiency_core.crossing_success_probability directly (the same
exact Poisson-rate formula the trigger-efficiency toy MC uses -- see its
module docstring for the full Poisson-superposition + Categorical-winner
derivation) with signal_lambda forced to all-zero: with no muon signal at
all, there is nothing for noise to compete against or lose a cell to, and
the formula's touched_vmms() already handles window spillover across a
VMM -- or, at a home-MMFE8 edge, across an MMFE8 -- boundary generically
(noise's rate/shape are natively per-VMM, so no special-casing is needed
the way the old touched_mmfe8s/window_hit_prob pair needed). relBCID
doesn't need separate marginalising either: it's already just another axis
the shared formula sums over.

Per muon, the up-to-16 crossing probabilities are combined via an EXACT
Poisson-binomial DP (`poisson_binomial_ge_k`, not simulated replicas) to
get P(score >= SCORE_THRESHOLD=4) directly -- one exact number per muon
per lumi, stored as a float branch. The fake-trigger rate at a given lumi
is the mean of that branch over all muons (plus its binomial-flavoured
spread across muons).

Usage:
  python3 fake_trigger_rate.py [muon_run]
      → generate HTCondor submit file
  python3 fake_trigger_rate.py [muon_run] --worker --file <xrd_url> --out-root <path>
      → process one NTUP file (called by Condor)
  python3 fake_trigger_rate.py [muon_run] --merge
      → merge all partial ROOT files into one
"""

import argparse
import os
import sys
from array import array

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import toy_mc as tm
import toy_efficiency_core as core

COATTO_DIR   = tm.COATTO_DIR
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = tm.EOS_DATA_DIR

CH_PER_VMM      = core.CH_PER_VMM
N_VMM_PER_MMFE8 = 8
N_MMFE8         = 16
N_BC_SLOT       = 11
CHANNEL_WINDOW  = core.CHANNEL_WINDOW   # 16, SAME window as the efficiency check

DEFAULT_MUON_RUN     = 516999
DEFAULT_GRIDS_PATH   = os.path.join(COATTO_DIR, "real_grids_v2.npz")
DEFAULT_LUMIS        = [20000.0, 50000.0, 75000.0]
DEFAULT_SCORE_THRESHOLD = 4


# ── Analytic per-crossing fake-hit probability ────────────────────────────────
# Reuses toy_efficiency_core.crossing_success_probability directly, with
# signal_lambda forced to zero -- see module docstring.

def crossing_fake_hit_prob(mmfe8, track_channel, target_lumi,
                            noise_intercept, noise_slope, noise_ch_pmf,
                            zero_signal_lambda, zero_signal_dist_pmf, dist_values):
    """Exact P(>=1 noise-only ART hit within +-CHANNEL_WINDOW of
    track_channel) for one track-state crossing, at one target lumi.
    noise_intercept/noise_slope: already sliced to this crossing's own
    (sector, layer), shape (N_VMM, N_BC_SLOT). Returns NaN if any touched
    VMM's noise fit is non-finite (uncalibrated cell) -- the caller must
    drop such crossings rather than let a single bad cell poison the whole
    muon's Poisson-binomial score, matching toy_efficiency_mmfe8_v2.py's
    own "uncalibrated cell" convention (skip the crossing/trial entirely,
    not floor-at-zero)."""
    vmms = core.touched_vmms(track_channel, CHANNEL_WINDOW)
    if not (np.all(np.isfinite(noise_intercept[vmms])) and np.all(np.isfinite(noise_slope[vmms]))):
        return np.nan
    return core.crossing_success_probability(
        mmfe8, track_channel, target_lumi,
        noise_intercept, noise_slope, noise_ch_pmf,
        zero_signal_lambda, zero_signal_dist_pmf, dist_values,
        window=CHANNEL_WINDOW)


def poisson_binomial_ge_k(probs, k):
    """Exact P(sum of independent Bernoulli(p_i) >= k) via the standard
    O(n^2) DP -- no sampling needed, exact and cheap for the <=16
    crossings a muon has."""
    n = len(probs)
    dp = np.zeros(n + 1)
    dp[0] = 1.0
    for p in probs:
        for j in range(n, 0, -1):
            dp[j] = dp[j] * (1.0 - p) + dp[j - 1] * p
        dp[0] *= (1.0 - p)
    return float(dp[k:].sum())


# ── Muon / track-state collection (same cuts as toy_mc.py, no lumi-bin
#    filter -- the muon's real geometric path is used at hypothetical
#    lumis that need not match the event's own, so all qualifying muons
#    across the run are used for maximum statistics) ──────────────────────────

def collect_events(xrd_url):
    """Returns list of events, each a list of (eta, phi, crossings) for
    that event's qualifying muons (events with zero qualifying muons are
    omitted). crossings is a list of (sector, layer, vmm_global,
    track_channel) for EVERY track state of that muon (not deduplicated --
    a muon with sector overlaps can have up to 16, several potentially in
    the same layer, and each is an independent chance to see a fake hit).

    Grouping by event (rather than flattening straight to a muon list) is
    required for a correct per-event fake-trigger rate: two muons in the
    SAME event can share detector regions (same VMM, or even just the same
    home MMFE8, whose noise the generative model draws ONCE for all 8 of
    its VMMs) -- their fake-trigger outcomes are then correlated, so they
    cannot be combined via an independence assumption (e.g. "P(>=1 fires)"
    = 1-prod(1-p_i) would be wrong). Reporting the SUM of the event's
    per-muon P(score>=threshold) values sidesteps this: by linearity of
    expectation, E[number of fake-triggering roads in the event] = sum of
    the individual muons' probabilities, exactly, with NO independence
    assumption needed at all -- see fake-trigger rate aggregation in
    worker()/merge()."""
    f = ROOT.TFile.Open(xrd_url)
    if not f or f.IsZombie():
        print(f"  WARNING: cannot open {xrd_url}, skipping")
        return []
    tree = f.Get("BasicTesterTree")
    if not tree:
        print(f"  WARNING: no BasicTesterTree in {xrd_url}, skipping")
        f.Close()
        return []

    tree.SetBranchStatus("*", 0)
    for br in ("mmTrackState_stationEta", "mmTrackState_stationIndex",
               "mmTrackState_stationPhi", "mmTrackState_MuonLink",
               "mmTrackState_channel", "mmTrackState_multiplet",
               "mmTrackState_gas_gap",
               "muons_pt", "muons_eta", "muons_phi", "muons_author"):
        tree.SetBranchStatus(br, 1)

    out = []
    for entry in tree:
        mu_pt, mu_eta, mu_phi, mu_auth = (entry.muons_pt, entry.muons_eta,
                                          entry.muons_phi, entry.muons_author)
        n_muons = len(mu_pt)

        ts_eta, ts_idx, ts_phi = (entry.mmTrackState_stationEta,
                                  entry.mmTrackState_stationIndex,
                                  entry.mmTrackState_stationPhi)
        ts_link, ts_ch = entry.mmTrackState_MuonLink, entry.mmTrackState_channel
        ts_mult, ts_gap = entry.mmTrackState_multiplet, entry.mmTrackState_gas_gap

        muon_crossings = [[] for _ in range(n_muons)]
        for k in range(len(ts_eta)):
            human_sec = tm.track_state_to_human_sector(ts_eta[k], ts_idx[k], ts_phi[k])
            if human_sec is None:
                continue
            mu = int(ts_link[k])
            if mu < 0 or mu >= n_muons:
                continue
            layer = (tm._uc(ts_mult[k]) - 1) * 4 + tm._uc(ts_gap[k])
            if layer < 1 or layer > 8:
                continue
            mmtp_ch = tm.track_state_mmtp_channel(ts_eta[k], ts_ch[k])
            if mmtp_ch < 0 or mmtp_ch > 8191:
                continue
            storage = tm.human_to_storage(human_sec)
            muon_crossings[mu].append((storage, layer, mmtp_ch // CH_PER_VMM, mmtp_ch))

        event_muons = []
        for mu in range(n_muons):
            if int(mu_auth[mu]) != 1:
                continue
            if float(mu_pt[mu]) <= tm.MUON_PT_MIN:
                continue
            abs_eta = abs(float(mu_eta[mu]))
            if abs_eta < tm.ETA_LO or abs_eta >= tm.ETA_HI:
                continue
            crossings = muon_crossings[mu]
            if not crossings:
                continue
            event_muons.append((float(mu_eta[mu]), float(mu_phi[mu]), crossings))

        if event_muons:
            out.append(event_muons)

    f.Close()
    return out


# ── Worker ─────────────────────────────────────────────────────────────────────

def worker(xrd_url, out_root, grids_path, lumis, threshold):
    print(f"Loading real Poisson-rate grids from {grids_path} …", flush=True)
    d = np.load(grids_path)
    noise_intercept, noise_slope, noise_ch_pmf = d["noise_intercept"], d["noise_slope"], d["noise_ch_pmf"]
    dist_values = d["dist_values"]
    zero_signal_lambda   = np.zeros((N_MMFE8, N_BC_SLOT))
    zero_signal_dist_pmf = np.zeros((N_MMFE8, N_BC_SLOT, len(dist_values)))

    events = collect_events(xrd_url)
    n_muons_total = sum(len(ev) for ev in events)
    print(f"Collected {len(events):,} events with >=1 qualifying muon "
          f"({n_muons_total:,} qualifying muons total)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")

    # Per-muon tree: one row per qualifying muon path -- useful for (eta,phi)
    # diagnostic maps of the per-road fake-trigger probability (a mean over
    # muons per bin is a valid expectation, unaffected by the same-event
    # correlation issue -- that issue only bites when COMBINING several
    # muons from the SAME event, which the per-event tree below handles).
    tree_mu = ROOT.TTree("fake_trigger", "Fake-trigger probability per muon path vs lumi")
    b_eta         = array('f', [0.])
    b_phi         = array('f', [0.])
    b_n_crossings = array('H', [0])
    tree_mu.Branch("eta", b_eta, "eta/F")
    tree_mu.Branch("phi", b_phi, "phi/F")
    tree_mu.Branch("n_crossings", b_n_crossings, "n_crossings/s")

    b_p_fake = {}
    for lumi in lumis:
        b_p_fake[lumi] = array('f', [0.])
        tree_mu.Branch(f"p_fake_{int(lumi)}", b_p_fake[lumi], f"p_fake_{int(lumi)}/F")

    # Per-event tree: one row per event with >=1 qualifying muon -- n_muons
    # and, per lumi, the SUM of that event's muons' p_fake. By linearity of
    # expectation this sum is exactly E[number of fake-triggering roads in
    # the event], with NO independence assumption needed even though
    # same-event muons can share noise-generating MMFE8s. This is the
    # correct per-event fake-trigger rate; mean(sum_p_fake) over events is
    # the headline number, not mean(p_fake) over muons.
    tree_ev = ROOT.TTree("fake_trigger_event", "Fake-trigger expected count per event vs lumi")
    b_ev_n_muons = array('H', [0])
    tree_ev.Branch("n_muons", b_ev_n_muons, "n_muons/s")
    b_sum_p_fake = {}
    for lumi in lumis:
        b_sum_p_fake[lumi] = array('f', [0.])
        tree_ev.Branch(f"sum_p_fake_{int(lumi)}", b_sum_p_fake[lumi], f"sum_p_fake_{int(lumi)}/F")

    n_uncalibrated = {lumi: 0 for lumi in lumis}
    n_crossings_total = 0

    for event_muons in events:
        event_sums = {lumi: 0.0 for lumi in lumis}
        for eta, phi, crossings in event_muons:
            b_eta[0]         = eta
            b_phi[0]         = phi
            b_n_crossings[0] = len(crossings)
            n_crossings_total += len(crossings)
            for lumi in lumis:
                probs = []
                for (sector, layer, vmm, ch) in crossings:
                    mmfe8 = ch // (N_VMM_PER_MMFE8 * CH_PER_VMM)
                    p = crossing_fake_hit_prob(
                        mmfe8, ch, lumi,
                        noise_intercept[sector, layer - 1], noise_slope[sector, layer - 1], noise_ch_pmf,
                        zero_signal_lambda, zero_signal_dist_pmf, dist_values)
                    if np.isfinite(p):
                        probs.append(p)
                    else:
                        n_uncalibrated[lumi] += 1
                pf = poisson_binomial_ge_k(probs, threshold) if probs else 0.0
                b_p_fake[lumi][0] = pf
                event_sums[lumi] += pf
            tree_mu.Fill()

        b_ev_n_muons[0] = len(event_muons)
        for lumi in lumis:
            b_sum_p_fake[lumi][0] = event_sums[lumi]
        tree_ev.Fill()

    print(f"crossings: {n_crossings_total:,}  "
          f"uncalibrated-cells-skipped per lumi: "
          f"{ {int(l): n_uncalibrated[l] for l in lumis} }")

    fout.cd()
    tree_mu.Write()
    tree_ev.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge ──────────────────────────────────────────────────────────────────────

def merge(muon_run, out_tag=None):
    tag = out_tag or str(muon_run)
    partial_dir = os.path.join(EOS_DATA_DIR, f"fake_trigger_rate_partial_{tag}")
    merged_path = os.path.join(EOS_DATA_DIR, f"fake_trigger_rate_{tag}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root"))
    if not partials:
        sys.exit(f"ERROR: no partial ROOT files in {partial_dir}")

    print(f"Merging {len(partials)} partial files → {merged_path} …")
    merger = ROOT.TFileMerger(False, False)
    merger.SetFastMethod(True)
    if not merger.OutputFile(merged_path, "RECREATE"):
        sys.exit(f"ERROR: TFileMerger cannot create {merged_path}")
    for path in partials:
        if not merger.AddFile(path, False):
            sys.exit(f"ERROR: TFileMerger cannot add {path}")
    if not merger.Merge():
        sys.exit("ERROR: TFileMerger::Merge() failed")
    print("Done.")


# ── Submit generation ──────────────────────────────────────────────────────────

def generate_submit(muon_run, grids_path, lumis, threshold, out_tag=None):
    src_txt = os.path.join(COATTO_DIR, f"art_bcid_vmm_{muon_run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: art_bcid_vmm_{muon_run}_files.txt not found — "
                 f"run 'python3 art_bcid_vmm.py {muon_run}' first.")

    tag = out_tag or str(muon_run)
    partial_dir = os.path.join(EOS_DATA_DIR, f"fake_trigger_rate_partial_{tag}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_fake_trigger_rate_{tag}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"fake_trigger_rate_{tag}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            xrd_url  = line.split(",")[0].strip()
            fname    = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir, f"fake_trigger_rate_{tag}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    lumi_arg = ",".join(str(int(l)) for l in lumis)
    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"fake_trigger_rate_{tag}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_fake_trigger_rate.sh
arguments         = $(xrd_url) $(outfile) {grids_path} {lumi_arg} {threshold}
output            = {log_dir}/$(ClusterID).$(ProcID).out
error             = {log_dir}/$(ClusterID).$(ProcID).err
log               = {log_dir}/condor_$(ClusterID).log
request_cpus      = 1
request_memory    = 4000
+JobFlavour       = "longlunch"
use_x509userproxy = true
x509userproxy     = /afs/cern.ch/user/l/lbojorqu/private/x509up

queue xrd_url, outfile from {files_txt}
""")

    merged    = os.path.join(EOS_DATA_DIR, f"fake_trigger_rate_{tag}.root")
    merge_cmd = f"python3 {script} {muon_run} --merge" + (f" --out-tag {tag}" if out_tag else "")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Muon run    : {muon_run}")
    print(f"Lumis       : {lumis}")
    print(f"Threshold   : {threshold}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")


# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_lumis(s):
    try:
        return [float(x.strip()) for x in s.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid --lumis value '{s}': expected comma-separated numbers, "
            f"e.g. '20000,50000,75000'")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("muon_run", type=int, nargs="?", default=DEFAULT_MUON_RUN,
                    help=f"run to take muons/track-states from (default: {DEFAULT_MUON_RUN})")
    ap.add_argument("--lumis", type=parse_lumis, default=DEFAULT_LUMIS,
                    help=f"comma-separated target lumis (default: {DEFAULT_LUMIS})")
    ap.add_argument("--threshold", type=int, default=DEFAULT_SCORE_THRESHOLD,
                    help=f"minimum coincidence count to count as a fake trigger (default: {DEFAULT_SCORE_THRESHOLD})")
    ap.add_argument("--grids-path", default=DEFAULT_GRIDS_PATH)
    ap.add_argument("--worker", action="store_true", help="process one NTUP file (called by Condor)")
    ap.add_argument("--file", default=None, metavar="XRD_URL")
    ap.add_argument("--out-root", default=None, metavar="PATH")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out-tag", default=None)
    args = ap.parse_args()

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(args.file, args.out_root, args.grids_path, args.lumis, args.threshold)
    elif args.merge:
        merge(args.muon_run, args.out_tag)
    else:
        generate_submit(args.muon_run, args.grids_path, args.lumis, args.threshold, args.out_tag)


if __name__ == "__main__":
    main()
