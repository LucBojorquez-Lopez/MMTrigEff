#!/usr/bin/env python3
"""
Stage 1 of the lumi-extrapolated toy MC, Poisson-rate redesign (v2) --
supersedes toy_efficiency_mmfe8.py's Monte-Carlo generative model with the
EXACT analytic formula in toy_efficiency_core.crossing_success_probability.
Event/muon/track-state selection is IDENTICAL to toy_efficiency_mmfe8.py
(reused verbatim below, same accumulate_efficiency.C-matching conventions) --
only what happens PER CROSSING changed: instead of drawing n_replicas
Monte-Carlo replays, this computes ONE exact success probability per
crossing, with zero sampling noise.

Consequences of going analytic:
  - No more n_replicas / no RNG at all -- each real crossing contributes
    EXACTLY once to both numerator and denominator.
  - h_num_vmm / h_num_eta are now THnD (float sums of probability, not
    integer counts of MC successes); h_den_vmm / h_den_eta stay THnI (plain
    trial counts, one per crossing).
  - Each crossing's own p is a genuinely different, continuously-varying
    value (depends on its exact track_channel, unlike the old model's
    binary MC outcome), so a naive binomial SEM sqrt(p_hat(1-p_hat)/N) is
    WRONG for the aggregate uncertainty -- that formula assumes N iid
    Bernoulli trials with one common p, not a mean of N DIFFERENT
    real-valued p_i's. h_num_sq_vmm / h_num_sq_eta (THnD, sum of p_i^2) are
    added alongside h_num so downstream code can get the correct
    sample-variance-based SEM instead (same two-running-sums pattern
    art_noise_vmm.py used before this redesign, just applied to a
    continuous p_i rather than a discrete per-event hit count). This still
    does NOT include Stage-1's OWN fit-parameter uncertainty (noise/signal
    intercept-slope sigma) -- that is a SEPARATE, not-yet-implemented
    propagation (see project memory, "Q7" / dropoff_rigorous_error.py-style
    shared-per-universe grid perturbation), deliberately deferred.
  - The --zero-signal fake-trigger-rate hack is retired -- fake_trigger_rate.py
    is being rebuilt as its own standalone script reusing the same shared
    analytic formula directly, not via this script.
  - Uncalibrated-crossing skip is now PER THE EXACT TOUCHED CELLS (the
    +-16-window's touched VMMs for noise, the home MMFE8 for signal), not a
    single coarse per-home-MMFE8 check -- a crossing is skipped (excluded
    from BOTH numerator and denominator, same convention as before) only if
    a cell it actually needs is uncalibrated, not merely because SOME
    unrelated cell in the grid is.

Two luminosity modes (mutually exclusive), same semantics as before:
  --use-own-lumi     each event's OWN measured lumi extrapolates noise's rate
  --target-lumi L    every event uses this FIXED L (extrapolation mode)
Signal's rate is constant vs luminosity either way (by construction of the
Q4 fixed-slope fit).

Three modes:
  python3 toy_efficiency_mmfe8_v2.py [muon_run] (--use-own-lumi | --target-lumi L)
      → generate HTCondor submit file
  python3 toy_efficiency_mmfe8_v2.py [muon_run] --worker --file <xrd_url> --out-root <path> ...
      → process one NTUP file (condor)
  python3 toy_efficiency_mmfe8_v2.py [muon_run] --merge --tag <tag>
      → merge all partial ROOT files into one

Output histograms:
  h_num_vmm / h_den_vmm  -- (sector[32], layer[8], VMM[128]); num=THnD, den=THnI
  h_num_eta / h_den_eta  -- (sector[32], layer[8], eta_block[14]); num=THnD, den=THnI

Prerequisite: real_grids_v2.npz must exist (python3 build_real_grids_v2.py).
"""

import argparse
import os
import sys

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import toy_efficiency_core as core

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

DEFAULT_MUON_RUN  = 516999
DEFAULT_GRIDS_PATH = os.path.join(COATTO_DIR, "real_grids_v2.npz")

MUON_PT_MIN = 20.0
ETA_LO      = 1.3
ETA_HI      = 2.7
N_ETA_BLOCKS = 14

N_SECTORS = 32
N_LAYERS  = 8
N_VMM     = 128
N_MMFE8   = 16

BIN_W       = 200.0
LUMI_LO     = 14000.0
LUMI_HI     = 24000.0


# ── Helpers (identical to toy_efficiency_mmfe8.py / toy_mc.py) ─────────────────

def _uc(c):
    return ord(c) if isinstance(c, str) else int(c)

def _sc(c):
    v = _uc(c)
    return v - 256 if v >= 128 else v

def human_to_storage(h):
    return h - 1 if h > 0 else 15 - h

def track_state_to_human_sector(eta_signed, stIdx, stPhi):
    eta_val = _sc(eta_signed)
    abs_eta = abs(eta_val)
    if abs_eta not in (1, 2):
        return None
    idx = _uc(stIdx)
    if idx < 55 or idx > 56:
        return None
    phi        = _uc(stPhi)
    side       = 1 if eta_val > 0 else -1
    sector_num = (phi - 1) * 2 + (1 if idx == 56 else 2)
    return side * sector_num

def track_state_mmtp_channel(eta_signed, ts_ch):
    ch = int(ts_ch) - 1
    if abs(_sc(eta_signed)) == 2:
        ch += 5120
    return ch

def get_sector(sourceID, moduleID):
    side = 1 if ((int(sourceID) >> 16) == 0x6b) else -1
    return side * ((int(moduleID) & 0xF) + 1)


def build_lumi_bin_map(muon_run):
    """dict {lb_number: lumi_value (float)} -- keeps the actual lumi VALUE,
    needed by --use-own-lumi mode."""
    path = os.path.join(COATTO_DIR, f"lumi_{muon_run}.csv")
    result = {}
    with open(path) as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            lumi  = float(parts[1])
            if lumi <= 0 or lumi < LUMI_LO or lumi >= LUMI_HI:
                continue
            result[int(parts[0])] = lumi
    return result


def load_grids(grids_path):
    d = np.load(grids_path)
    return (d["noise_intercept"], d["noise_slope"], d["noise_ch_pmf"],
            d["signal_lambda"], d["signal_dist_pmf"], d["dist_values"])


# ── Histogram factory ────────────────────────────────────────────────────────────

def make_histograms(tag):
    nbins_vmm = np.array([N_SECTORS, N_LAYERS, N_VMM], dtype=np.int32)
    xlo_vmm   = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    xhi_vmm   = np.array([32.0, 9.0, float(N_VMM)], dtype=np.float64)
    h_num_vmm = ROOT.THnD("h_num_vmm", f"Toy-MC efficiency numerator (prob. sum), VMM ({tag});Sector;Layer;VMM",
                          3, nbins_vmm, xlo_vmm, xhi_vmm)
    h_num_sq_vmm = ROOT.THnD("h_num_sq_vmm", f"Sum of (per-crossing p)^2, VMM ({tag});Sector;Layer;VMM",
                             3, nbins_vmm, xlo_vmm, xhi_vmm)
    h_den_vmm = ROOT.THnI("h_den_vmm", f"Toy-MC efficiency denominator (trials), VMM ({tag});Sector;Layer;VMM",
                          3, nbins_vmm, xlo_vmm, xhi_vmm)

    nbins_eta = np.array([N_SECTORS, N_LAYERS, N_ETA_BLOCKS], dtype=np.int32)
    xlo_eta   = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    xhi_eta   = np.array([32.0, 9.0, float(N_ETA_BLOCKS)], dtype=np.float64)
    h_num_eta = ROOT.THnD("h_num_eta", f"Toy-MC efficiency numerator (prob. sum), eta-block ({tag});Sector;Layer;EtaBlock",
                          3, nbins_eta, xlo_eta, xhi_eta)
    h_num_sq_eta = ROOT.THnD("h_num_sq_eta", f"Sum of (per-crossing p)^2, eta-block ({tag});Sector;Layer;EtaBlock",
                             3, nbins_eta, xlo_eta, xhi_eta)
    h_den_eta = ROOT.THnI("h_den_eta", f"Toy-MC efficiency denominator (trials), eta-block ({tag});Sector;Layer;EtaBlock",
                          3, nbins_eta, xlo_eta, xhi_eta)

    return h_num_vmm, h_num_sq_vmm, h_den_vmm, h_num_eta, h_num_sq_eta, h_den_eta


# ── Worker ───────────────────────────────────────────────────────────────────────

def worker(muon_run, xrd_url, out_root, use_own_lumi, target_lumi, grids_path):
    print(f"Loading real Poisson-rate grids from {grids_path} …", flush=True)
    (noise_intercept, noise_slope, noise_ch_pmf,
     signal_lambda, signal_dist_pmf, dist_values) = load_grids(grids_path)

    lumi_map = build_lumi_bin_map(muon_run)
    if not lumi_map:
        sys.exit(f"ERROR: lumi_{muon_run}.csv produced an empty bin map")

    h_num_vmm, h_num_sq_vmm, h_den_vmm, h_num_eta, h_num_sq_eta, h_den_eta = make_histograms(muon_run)
    c_vmm = np.zeros(3, dtype=np.float64)
    c_eta = np.zeros(3, dtype=np.float64)

    f = ROOT.TFile.Open(xrd_url)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {xrd_url}")
    tree = f.Get("BasicTesterTree")
    if not tree:
        sys.exit("ERROR: BasicTesterTree not found")

    tree.SetBranchStatus("*", 0)
    for br in ("lbNumber",
               "mmTrackState_stationEta", "mmTrackState_stationIndex",
               "mmTrackState_stationPhi", "mmTrackState_MuonLink",
               "mmTrackState_channel", "mmTrackState_multiplet",
               "mmTrackState_gas_gap",
               "muons_pt", "muons_eta", "muons_author",
               "MMTP_sourceID", "MMTP_moduleID"):
        tree.SetBranchStatus(br, 1)

    n_entries      = tree.GetEntries()
    n_lumi_skip    = 0
    n_trials       = 0
    n_uncalibrated = 0
    sum_p          = 0.0

    for iev, entry in enumerate(tree):
        if iev % 10000 == 0:
            print(f"  {iev}/{n_entries}", end="\r", flush=True)

        lb        = int(entry.lbNumber)
        lumi_here = lumi_map.get(lb)
        if lumi_here is None:
            n_lumi_skip += 1
            continue

        mu_pt   = entry.muons_pt
        mu_eta  = entry.muons_eta
        mu_auth = entry.muons_author
        n_muons = len(mu_pt)

        ts_eta  = entry.mmTrackState_stationEta
        ts_idx  = entry.mmTrackState_stationIndex
        ts_phi  = entry.mmTrackState_stationPhi
        ts_link = entry.mmTrackState_MuonLink
        ts_ch   = entry.mmTrackState_channel
        ts_mult = entry.mmTrackState_multiplet
        ts_gap  = entry.mmTrackState_gas_gap

        src = entry.MMTP_sourceID
        mod = entry.MMTP_moduleID
        active_sectors = {get_sector(src[i], mod[i]) for i in range(len(src))}

        for k in range(len(ts_eta)):
            human_sec = track_state_to_human_sector(ts_eta[k], ts_idx[k], ts_phi[k])
            if human_sec is None:
                continue
            mu = int(ts_link[k])
            if mu < 0 or mu >= n_muons:
                continue
            if int(mu_auth[mu]) != 1:
                continue
            if float(mu_pt[mu]) <= MUON_PT_MIN:
                continue
            abs_eta = abs(float(mu_eta[mu]))
            if abs_eta < ETA_LO or abs_eta >= ETA_HI:
                continue
            eta_block = int((abs_eta - ETA_LO) / 0.1)

            if human_sec not in active_sectors:
                continue

            layer = (_uc(ts_mult[k]) - 1) * 4 + _uc(ts_gap[k])
            if layer < 1 or layer > 8:
                continue
            mmtp_ch = track_state_mmtp_channel(ts_eta[k], ts_ch[k])
            if mmtp_ch < 0 or mmtp_ch > 8191:
                continue

            storage = human_to_storage(human_sec)
            vmm     = mmtp_ch // 64
            mmfe8   = mmtp_ch // 512

            target = lumi_here if use_own_lumi else target_lumi

            vmms = core.touched_vmms(mmtp_ch)
            n_icpt_slice  = noise_intercept[storage, layer - 1][vmms]
            n_slope_slice = noise_slope[storage, layer - 1][vmms]
            s_lambda_home = signal_lambda[storage, layer - 1, mmfe8]
            if not (np.all(np.isfinite(n_icpt_slice)) and np.all(np.isfinite(n_slope_slice))
                    and np.all(np.isfinite(s_lambda_home))):
                n_uncalibrated += 1
                continue

            p = core.crossing_success_probability(
                mmfe8, mmtp_ch, target,
                noise_intercept[storage, layer - 1], noise_slope[storage, layer - 1], noise_ch_pmf,
                signal_lambda[storage, layer - 1], signal_dist_pmf, dist_values)

            c_vmm[0] = float(storage); c_vmm[1] = float(layer); c_vmm[2] = float(vmm)
            h_den_vmm.Fill(c_vmm)
            h_num_vmm.Fill(c_vmm, p)
            h_num_sq_vmm.Fill(c_vmm, p * p)
            c_eta[0] = float(storage); c_eta[1] = float(layer); c_eta[2] = float(eta_block)
            h_den_eta.Fill(c_eta)
            h_num_eta.Fill(c_eta, p)
            h_num_sq_eta.Fill(c_eta, p * p)
            n_trials += 1
            sum_p += p

    eff = 100.0 * sum_p / n_trials if n_trials > 0 else 0.0
    print(f"\n  {n_entries}/{n_entries} — lumi-skipped: {n_lumi_skip:,}  "
          f"uncalibrated-crossings-skipped: {n_uncalibrated:,}  "
          f"trials: {n_trials:,}  mean P(success): {eff:.2f}%")
    f.Close()

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    h_num_vmm.Write(); h_num_sq_vmm.Write(); h_den_vmm.Write()
    h_num_eta.Write(); h_num_sq_eta.Write(); h_den_eta.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge ────────────────────────────────────────────────────────────────────────

def merge(muon_run, tag):
    partial_dir = os.path.join(EOS_DATA_DIR, f"toy_efficiency_mmfe8_v2_partial_{muon_run}_{tag}")
    merged_path = os.path.join(EOS_DATA_DIR, f"toy_efficiency_mmfe8_v2_{muon_run}_{tag}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root")
    )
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


# ── Submit generation ─────────────────────────────────────────────────────────────

def generate_submit(muon_run, tag, use_own_lumi, target_lumi, grids_path):
    src_txt = os.path.join(COATTO_DIR, f"art_bcid_vmm_{muon_run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: art_bcid_vmm_{muon_run}_files.txt not found — "
                 f"run 'python3 art_bcid_vmm.py {muon_run}' first.")

    partial_dir = os.path.join(EOS_DATA_DIR, f"toy_efficiency_mmfe8_v2_partial_{muon_run}_{tag}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_toy_efficiency_mmfe8_v2_{muon_run}_{tag}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"toy_efficiency_mmfe8_v2_{muon_run}_{tag}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            xrd_url  = line.split(",")[0].strip()
            fname    = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir, f"toy_eff_mmfe8_v2_{muon_run}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    lumi_arg = "OWNLUMI" if use_own_lumi else str(target_lumi)
    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"toy_efficiency_mmfe8_v2_{muon_run}_{tag}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_toy_efficiency_mmfe8_v2.sh
arguments         = $(xrd_url) $(outfile) {muon_run} {lumi_arg} {grids_path}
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

    merged    = os.path.join(EOS_DATA_DIR, f"toy_efficiency_mmfe8_v2_{muon_run}_{tag}.root")
    merge_cmd = f"python3 {script} {muon_run} --merge --tag {tag}"
    print(f"Muon run    : {muon_run}")
    print(f"Lumi mode   : {'own-lumi (cross-validation)' if use_own_lumi else f'fixed target={target_lumi}'}")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("muon_run", type=int, nargs="?", default=DEFAULT_MUON_RUN)
    lumi_group = ap.add_mutually_exclusive_group()
    lumi_group.add_argument("--use-own-lumi", action="store_true")
    lumi_group.add_argument("--target-lumi", type=float, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--grids-path", default=DEFAULT_GRIDS_PATH)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--file", default=None, metavar="XRD_URL")
    ap.add_argument("--out-root", default=None, metavar="PATH")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.merge and args.tag:
        tag = args.tag
    else:
        if not args.use_own_lumi and args.target_lumi is None:
            ap.error("must specify either --use-own-lumi or --target-lumi L")
        tag = args.tag or ("ownlumi" if args.use_own_lumi else f"lumi{int(args.target_lumi)}")

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(args.muon_run, args.file, args.out_root, args.use_own_lumi, args.target_lumi, args.grids_path)
    elif args.merge:
        merge(args.muon_run, tag)
    else:
        generate_submit(args.muon_run, tag, args.use_own_lumi, args.target_lumi, args.grids_path)


if __name__ == "__main__":
    main()
