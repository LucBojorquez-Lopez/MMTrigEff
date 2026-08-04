#!/usr/bin/env python3
"""
Toy tracking-efficiency Monte Carlo built from per-VMM ART hit efficiencies.

Three modes:
  python3 toy_mc.py [muon_run]
      → generate HTCondor submit file

  python3 toy_mc.py [muon_run] --worker --file <xrd_url> --out-root <path>
      → process one NTUP file (called by Condor)

  python3 toy_mc.py [muon_run] --merge
      → merge all partial ROOT files into one

Efficiency source (either one, --toy-eff-path overrides --run/--lumi-bins):
  art_vmm_{--run}.root  (default --run 517009)
  h_vmm_num / h_vmm_ts summed over the lumi bins supplied via --lumi-bins.
  or: toy_efficiency_mmfe8.py's Stage-1 output (h_num_vmm/h_den_vmm) via
  --toy-eff-path, for lumi-extrapolated efficiencies.
  Both loaders return (p_hat, sigma_p_hat) per VMM -- the binomial standard
  error of p_hat. VMMs with zero denominator get (0.0, 0.0).

Muon selection (per event):
  Event lumi block must map to one of the requested lumi bins.
  muon_author == 1,  muon_pt > 20 GeV,  |muon_eta| in [1.3, 2.7)

For each qualifying muon the set of (sector_storage, layer, VMM) triplets is
collected from its mmTrackState entries. p_hat's own estimation uncertainty
is folded in by resampling p ~ Normal(p_hat, sigma_p_hat) ONCE per muon
(shared across that muon's own n_replicas -- a VMM's efficiency doesn't
change between replicas of the same crossing). This is an approximation,
not the fully rigorous scheme: a proper treatment would draw ONE value per
VMM per simulated "universe", shared by EVERY muon that crosses it, so that
muons reusing the same VMM move together if its true efficiency differs
from our estimate. Independent per-muon resampling misses that shared
correlation, undercounting the added variance specifically when a bin's
muons reuse VMMs (rigorous: variance ~ usage_count^2 per VMM; this scheme
only gives usage_count^1) -- but it's still a real improvement over
treating p_hat as exact (zero added variance), and is exact whenever a
bin's muons don't reuse the same VMM. sigma_sq_sum is also stored per row
as a diagnostic / ingredient for a future more rigorous correction, even
though the resampling above already applies its own (approximate) fix.
Each replica is stored as one row:
  score         (UShort_t) – number of VMMs where the Bernoulli fired
  eta           (Float_t)  – muons_eta
  phi           (Float_t)  – muons_phi
  sigma_sq_sum  (Float_t)  – sum of sigma_p_hat^2 over this muon's crossed
                             VMMs (identical across all of one muon's own
                             replicas)

Output TTree name: toy_mc
Output file: {EOS_DATA_DIR}/toy_mc_{muon_run}.root  (after --merge)
"""

import argparse
import os
import sys
from array import array

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

MUON_PT_MIN = 20.0
ETA_LO      = 1.3
ETA_HI      = 2.7

BIN_W       = 400.0
LUMI_LO     = 9000.0
LUMI_HI     = 23000.0
N_LUMI_BINS = 35

N_SECTORS = 32
N_LAYERS  = 8
N_VMM     = 128

DEFAULT_MUON_RUN   = 516999
DEFAULT_EFF_RUN    = 517009
DEFAULT_LUMI_BINS  = "30,31,32,33,34"
DEFAULT_N_REPLICAS = 10


# ── Helpers (identical to art_bcid_vmm.py) ────────────────────────────────────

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


# ── Lumi bin map ───────────────────────────────────────────────────────────────

def build_lumi_bin_map(muon_run):
    """Read lumi_{muon_run}.csv → dict {lb_number: lumi_bin_index}."""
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
            result[int(parts[0])] = int((lumi - LUMI_LO) / BIN_W)
    return result


# ── Efficiency loading ─────────────────────────────────────────────────────────

def _binomial_sem(n, t):
    """Standard binomial standard error of p=n/t. 0 for t<=0 (no info) --
    the caller must treat that cell as having efficiency 0 with no spread,
    same as the existing zero-denominator fallback."""
    if t <= 0:
        return 0.0, 0.0
    p = n / t
    return p, np.sqrt(max(p * (1.0 - p), 0.0) / t)


def load_efficiency_map(eff_run, lumi_bins_set):
    """
    Open art_vmm_{eff_run}.root and sum h_vmm_num / h_vmm_ts over every lumi
    bin in lumi_bins_set. Returns dict {(sector_storage, layer, vmm):
    (p_hat, sigma_p_hat)} -- sigma_p_hat is the binomial standard error,
    NOT baked into a fixed point estimate: worker() resamples p per muon
    from Normal(p_hat, sigma_p_hat) so the final score distribution
    reflects both the underlying Bernoulli randomness AND the estimation
    uncertainty in p_hat itself (otherwise the latter is silently dropped
    and the final error bars come out too small). Zero-denominator cells
    get (0.0, 0.0).

    Histogram axes (4D):
      0  sector_storage  [0,32)  – bin s+1 for value s
      1  layer           [1, 9)  – bin l   for value l  (range starts at 1)
      2  VMM             [0,128) – bin v+1 for value v
      3  lumi_bin        [0,35)  – bin lb+1 for value lb
    """
    path = os.path.join(EOS_DATA_DIR, f"art_vmm_{eff_run}.root")
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open efficiency file {path}")
    h_num = f.Get("h_vmm_num")
    h_ts  = f.Get("h_vmm_ts")
    if not h_num or not h_ts:
        sys.exit("ERROR: h_vmm_num or h_vmm_ts not found in efficiency file")

    eff_map = {}
    idx = np.zeros(4, dtype=np.int32)

    for s in range(N_SECTORS):
        idx[0] = s + 1
        for l in range(1, N_LAYERS + 1):
            idx[1] = l
            for v in range(N_VMM):
                idx[2] = v + 1
                n_tot  = 0
                t_tot  = 0
                for lb in lumi_bins_set:
                    idx[3] = lb + 1
                    gbin   = h_num.GetBin(idx)   # same index for both (same axes)
                    n_tot += h_num.GetBinContent(gbin)
                    t_tot += h_ts.GetBinContent(gbin)
                eff_map[(s, l, v)] = _binomial_sem(n_tot, t_tot)

    f.Close()
    return eff_map


def load_efficiency_map_from_toy(toy_eff_path):
    """Alternate efficiency source: h_num_vmm / h_den_vmm from
    toy_efficiency_mmfe8.py's Stage-1 output (lumi-extrapolated, per-VMM,
    generated from the noise+signal toy MC rather than real per-lumi-bin
    data). No lumi-bin axis -- the target luminosity was already fixed at
    Stage-1 generation time (baked into which --tag file you point at
    here), so this just reads the whole (sector, layer, VMM) grid directly.

    Returns dict {(sector, layer, vmm): (p_hat, sigma_p_hat)}, same
    binomial-SEM convention as load_efficiency_map -- see its docstring for
    why sigma_p_hat needs to be carried forward rather than discarded.

    Histogram axes (3D): sector[0,32), layer[1,9), VMM[0,128) -- same sector/
    layer/VMM convention as load_efficiency_map, just one axis fewer.
    """
    f = ROOT.TFile.Open(toy_eff_path)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open toy efficiency file {toy_eff_path}")
    h_num = f.Get("h_num_vmm")
    h_den = f.Get("h_den_vmm")
    if not h_num or not h_den:
        sys.exit("ERROR: h_num_vmm or h_den_vmm not found in toy efficiency file")

    eff_map = {}
    idx = np.zeros(3, dtype=np.int32)
    for s in range(N_SECTORS):
        idx[0] = s + 1
        for l in range(1, N_LAYERS + 1):
            idx[1] = l
            for v in range(N_VMM):
                idx[2] = v + 1
                gbin = h_num.GetBin(idx)
                n = h_num.GetBinContent(gbin)
                t = h_den.GetBinContent(gbin)
                eff_map[(s, l, v)] = _binomial_sem(n, t)

    f.Close()
    return eff_map


def load_efficiency_map_from_toy_v2(toy_eff_path):
    """Alternate efficiency source: toy_efficiency_mmfe8_v2.py's (Poisson-rate
    redesign) Stage-1 output. h_num_vmm is now a SUM OF EXACT PER-CROSSING
    PROBABILITIES (float, THnD), not a count of MC successes -- each
    crossing's own p varies continuously (depends on its exact
    track_channel), so a binomial SEM sqrt(p(1-p)/N) is the WRONG formula
    here (it assumes N iid Bernoulli draws of one common p). Uses the
    sample-variance formula instead (same two-running-sums pattern as
    art_noise_vmm.py's old h_hits/h_hits_sq, here p_i replacing the discrete
    hit count), via h_num_sq_vmm (sum of p_i^2):
      mean = h_num_vmm / h_den_vmm
      var  = (h_num_sq_vmm - h_den_vmm*mean^2) / (h_den_vmm - 1)
      sigma_p_hat = sqrt(var / h_den_vmm)
    This captures crossing-to-crossing spread (different track_channel
    positions etc.) but NOT Stage-1's own fit-parameter uncertainty
    (noise/signal intercept-slope sigma) -- that is a separate,
    not-yet-implemented propagation (see project memory, "Q7"), so this is
    still an UNDERESTIMATE of the true total uncertainty, same caveat as
    the original per-muon-independent scheme this project already knows
    about (dropoff_rigorous_error.py).

    Returns dict {(sector, layer, vmm): (p_hat, sigma_p_hat)}, den<2 -> (p_hat, 0.0)
    (not enough points to estimate a spread).
    """
    f = ROOT.TFile.Open(toy_eff_path)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open toy efficiency file {toy_eff_path}")
    h_num    = f.Get("h_num_vmm")
    h_num_sq = f.Get("h_num_sq_vmm")
    h_den    = f.Get("h_den_vmm")
    if not h_num or not h_num_sq or not h_den:
        sys.exit("ERROR: h_num_vmm / h_num_sq_vmm / h_den_vmm not found in toy efficiency file")

    eff_map = {}
    idx = np.zeros(3, dtype=np.int32)
    for s in range(N_SECTORS):
        idx[0] = s + 1
        for l in range(1, N_LAYERS + 1):
            idx[1] = l
            for v in range(N_VMM):
                idx[2] = v + 1
                gbin = h_num.GetBin(idx)
                n    = h_num.GetBinContent(gbin)
                n_sq = h_num_sq.GetBinContent(gbin)
                t    = h_den.GetBinContent(gbin)
                if t <= 0:
                    eff_map[(s, l, v)] = (0.0, 0.0)
                    continue
                mean = n / t
                if t < 2:
                    eff_map[(s, l, v)] = (mean, 0.0)
                    continue
                var = max((n_sq - t * mean * mean) / (t - 1.0), 0.0)
                eff_map[(s, l, v)] = (mean, np.sqrt(var / t))

    f.Close()
    return eff_map


def _toy_file_is_v2(toy_eff_path):
    f = ROOT.TFile.Open(toy_eff_path)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open toy efficiency file {toy_eff_path}")
    is_v2 = bool(f.Get("h_num_sq_vmm"))
    f.Close()
    return is_v2


# ── Worker ─────────────────────────────────────────────────────────────────────

def worker(muon_run, xrd_url, out_root, eff_run, lumi_bins_set, n_replicas, toy_eff_path=None):
    if toy_eff_path:
        if _toy_file_is_v2(toy_eff_path):
            print(f"Loading efficiency from toy-MC Stage-1 v2 (analytic) output {toy_eff_path} …", flush=True)
            eff_map = load_efficiency_map_from_toy_v2(toy_eff_path)
        else:
            print(f"Loading efficiency from toy-MC Stage-1 output {toy_eff_path} …", flush=True)
            eff_map = load_efficiency_map_from_toy(toy_eff_path)
    else:
        print(f"Loading efficiency from run {eff_run}, "
              f"lumi bins {sorted(lumi_bins_set)} …", flush=True)
        eff_map = load_efficiency_map(eff_run, lumi_bins_set)

    lumi_bin_map = build_lumi_bin_map(muon_run)
    if not lumi_bin_map:
        sys.exit(f"ERROR: lumi_{muon_run}.csv produced an empty map")

    rng = np.random.default_rng()

    # ── Output ────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout     = ROOT.TFile(out_root, "RECREATE")
    tree_out = ROOT.TTree(
        "toy_mc",
        f"Toy tracking MC (muons run {muon_run}, eff run {eff_run})"
    )
    b_score   = array('H', [0])
    b_eta     = array('f', [0.])
    b_phi     = array('f', [0.])
    b_sigmasq = array('f', [0.])
    tree_out.Branch("score",    b_score,   "score/s")
    tree_out.Branch("eta",      b_eta,     "eta/F")
    tree_out.Branch("phi",      b_phi,     "phi/F")
    tree_out.Branch("sigma_sq_sum", b_sigmasq, "sigma_sq_sum/F")

    # ── Input ─────────────────────────────────────────────────────────────────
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
               "muons_pt", "muons_eta", "muons_phi", "muons_author"):
        tree.SetBranchStatus(br, 1)

    n_entries    = tree.GetEntries()
    n_lumi_skip  = 0
    n_muons_used = 0

    # ── Event loop ────────────────────────────────────────────────────────────
    for iev, entry in enumerate(tree):
        if iev % 10000 == 0:
            print(f"  {iev}/{n_entries}", end="\r", flush=True)

        lb       = int(entry.lbNumber)
        lumi_bin = lumi_bin_map.get(lb)
        if lumi_bin is None or lumi_bin not in lumi_bins_set:
            n_lumi_skip += 1
            continue

        mu_pt   = entry.muons_pt
        mu_eta  = entry.muons_eta
        mu_phi  = entry.muons_phi
        mu_auth = entry.muons_author
        n_muons = len(mu_pt)

        ts_eta  = entry.mmTrackState_stationEta
        ts_idx  = entry.mmTrackState_stationIndex
        ts_phi  = entry.mmTrackState_stationPhi
        ts_link = entry.mmTrackState_MuonLink
        ts_ch   = entry.mmTrackState_channel
        ts_mult = entry.mmTrackState_multiplet
        ts_gap  = entry.mmTrackState_gas_gap

        # Build per-muon set of (sector_storage, layer, VMM) from track states
        muon_vmms = [set() for _ in range(n_muons)]
        for k in range(len(ts_eta)):
            human_sec = track_state_to_human_sector(ts_eta[k], ts_idx[k], ts_phi[k])
            if human_sec is None:
                continue
            mu = int(ts_link[k])
            if mu < 0 or mu >= n_muons:
                continue
            layer = (_uc(ts_mult[k]) - 1) * 4 + _uc(ts_gap[k])
            if layer < 1 or layer > 8:
                continue
            mmtp_ch = track_state_mmtp_channel(ts_eta[k], ts_ch[k])
            if mmtp_ch < 0 or mmtp_ch > 8191:
                continue
            storage = human_to_storage(human_sec)
            muon_vmms[mu].add((storage, layer, mmtp_ch // 64))

        # Qualify muons and run MC
        for mu in range(n_muons):
            if int(mu_auth[mu]) != 1:
                continue
            if float(mu_pt[mu]) <= MUON_PT_MIN:
                continue
            abs_eta = abs(float(mu_eta[mu]))
            if abs_eta < ETA_LO or abs_eta >= ETA_HI:
                continue
            vmm_list = list(muon_vmms[mu])
            if not vmm_list:
                continue

            p_hat   = np.array([eff_map.get(key, (0.0, 0.0))[0] for key in vmm_list])
            p_sigma = np.array([eff_map.get(key, (0.0, 0.0))[1] for key in vmm_list])
            b_eta[0]        = float(mu_eta[mu])
            b_phi[0]        = float(mu_phi[mu])
            b_sigmasq[0]    = float(np.sum(p_sigma ** 2))

            # Resample p ONCE per muon (shared across that muon's own
            # n_replicas, not refreshed per replica): folds sigma_p_hat's
            # estimation uncertainty into the score. This is an
            # approximation, not the fully rigorous scheme -- a fresh
            # independent draw per muon means two DIFFERENT muons that
            # happen to cross the SAME VMM get independently-sampled values
            # for it, rather than sharing one draw the way a proper
            # per-VMM-global ensemble would. That undercounts the added
            # variance specifically when a bin's muons reuse VMMs (the
            # rigorous version scales as usage_count^2 per VMM; this scheme
            # only gives usage_count^1) -- but it's still strictly better
            # than using p_hat as if it were exact (zero added variance),
            # and exact whenever a bin's muons don't reuse the same VMM.
            effs = np.clip(rng.normal(p_hat, p_sigma), 0.0, 1.0)

            for _ in range(n_replicas):
                b_score[0] = int((rng.random(len(vmm_list)) < effs).sum())
                tree_out.Fill()

            n_muons_used += 1

    print(f"  {n_entries}/{n_entries} — "
          f"lumi-skipped: {n_lumi_skip:,}  "
          f"qualifying muons: {n_muons_used:,}  "
          f"output rows: {n_muons_used * n_replicas:,}")
    f.Close()

    fout.cd()
    tree_out.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge ──────────────────────────────────────────────────────────────────────

def merge(muon_run, out_tag=None):
    tag = out_tag or str(muon_run)
    partial_dir = os.path.join(EOS_DATA_DIR, f"toy_mc_partial_{tag}")
    merged_path = os.path.join(EOS_DATA_DIR, f"toy_mc_{tag}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root")
    )
    if not partials:
        sys.exit(f"ERROR: no partial ROOT files in {partial_dir}")

    print(f"Merging {len(partials)} partial files → {merged_path} …")

    BATCH_SIZE = 15
    batches    = [partials[i:i + BATCH_SIZE]
                  for i in range(0, len(partials), BATCH_SIZE)]

    if len(batches) == 1:
        _tfilemerge(partials, merged_path)
    else:
        tmp_paths = []
        for idx, batch in enumerate(batches):
            tmp = os.path.join(EOS_DATA_DIR,
                               f"_tmp_toymc_{tag}_b{idx:03d}.root")
            print(f"  Batch {idx + 1}/{len(batches)}: "
                  f"{len(batch)} files → {os.path.basename(tmp)}", flush=True)
            _tfilemerge(batch, tmp)
            tmp_paths.append(tmp)
        print(f"  Final pass: {len(tmp_paths)} batches → {merged_path}",
              flush=True)
        _tfilemerge(tmp_paths, merged_path)
        for tmp in tmp_paths:
            os.remove(tmp)

    print("Done.")


def _tfilemerge(inputs, output):
    merger = ROOT.TFileMerger(False, False)
    merger.SetFastMethod(True)
    if not merger.OutputFile(output, "RECREATE"):
        sys.exit(f"ERROR: TFileMerger cannot create {output}")
    for path in inputs:
        if not merger.AddFile(path, False):
            sys.exit(f"ERROR: TFileMerger cannot add {path}")
    if not merger.Merge():
        sys.exit("ERROR: TFileMerger::Merge() failed")


# ── Submit generation ──────────────────────────────────────────────────────────

def generate_submit(muon_run, eff_run, lumi_bins_str, n_replicas, toy_eff_path=None, out_tag=None):
    src_txt = os.path.join(COATTO_DIR, f"art_bcid_vmm_{muon_run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: art_bcid_vmm_{muon_run}_files.txt not found — "
                 f"run 'python3 art_bcid_vmm.py {muon_run}' first.")

    tag = out_tag or (f"{muon_run}_toy_{os.path.splitext(os.path.basename(toy_eff_path))[0]}"
                      if toy_eff_path else str(muon_run))

    partial_dir = os.path.join(EOS_DATA_DIR, f"toy_mc_partial_{tag}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_toy_mc_{tag}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"toy_mc_{tag}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            xrd_url  = line.split(",")[0].strip()
            fname    = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir,
                                    f"toy_mc_{tag}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    toy_eff_arg = toy_eff_path if toy_eff_path else "NONE"
    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"toy_mc_{tag}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_toy_mc.sh
arguments         = $(xrd_url) $(outfile) {muon_run} {eff_run} {lumi_bins_str} {n_replicas} {toy_eff_arg}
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

    merged    = os.path.join(EOS_DATA_DIR, f"toy_mc_{tag}.root")
    merge_cmd = f"python3 {script} {muon_run} --merge" + (f" --out-tag {tag}" if out_tag or toy_eff_path else "")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Muon run    : {muon_run}")
    if toy_eff_path:
        print(f"Eff source  : toy MC Stage-1 output {toy_eff_path}")
    else:
        print(f"Eff run     : {eff_run}")
        print(f"Lumi bins   : {lumi_bins_str}")
    print(f"Replicas/μ  : {n_replicas}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")


# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_lumi_bins(s):
    """Accept a comma-separated string of lumi bin indices, e.g. '30,31,32,33,34'."""
    try:
        return frozenset(int(x.strip()) for x in s.split(",") if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid --lumi-bins value '{s}': expected comma-separated integers, "
            f"e.g. '30,31,32,33,34'")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "muon_run", type=int, nargs="?", default=DEFAULT_MUON_RUN,
        help=f"run to take muons from (default: {DEFAULT_MUON_RUN})")
    ap.add_argument(
        "--run", type=int, default=DEFAULT_EFF_RUN, dest="eff_run",
        help=f"run whose art_vmm_{{run}}.root supplies per-VMM efficiencies "
             f"(default: {DEFAULT_EFF_RUN})")
    ap.add_argument(
        "--lumi-bins", type=str, default=DEFAULT_LUMI_BINS,
        help=f"comma-separated lumi bin indices for both muon selection and "
             f"efficiency integration (default: '{DEFAULT_LUMI_BINS}')")
    ap.add_argument(
        "--n-replicas", type=int, default=DEFAULT_N_REPLICAS,
        help=f"Bernoulli-trial replicas per qualifying muon (default: {DEFAULT_N_REPLICAS})")
    ap.add_argument(
        "--worker", action="store_true",
        help="process one NTUP file (called by Condor)")
    ap.add_argument(
        "--file", default=None, metavar="XRD_URL",
        help="(--worker) XRootD URL of the input NTUP file")
    ap.add_argument(
        "--out-root", default=None, metavar="PATH",
        help="(--worker) output ROOT file path")
    ap.add_argument(
        "--merge", action="store_true",
        help="merge all partial ROOT files into one merged ROOT file")
    ap.add_argument(
        "--toy-eff-path", default=None, metavar="PATH",
        help="use toy_efficiency_mmfe8.py's Stage-1 output (h_num_vmm/h_den_vmm) "
             "as the efficiency source instead of art_vmm_{run}.root -- overrides "
             "--run/--lumi-bins, since the target lumi is already fixed at "
             "Stage-1 generation time")
    ap.add_argument(
        "--out-tag", default=None,
        help="output filename tag (default: muon_run, or an auto-derived tag "
             "when --toy-eff-path is given) -- must match between generate-submit "
             "and --merge for a given run")
    args = ap.parse_args()

    lumi_bins_set = parse_lumi_bins(args.lumi_bins)

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(args.muon_run, args.file, args.out_root,
               args.eff_run, lumi_bins_set, args.n_replicas, args.toy_eff_path)
    elif args.merge:
        merge(args.muon_run, args.out_tag)
    else:
        generate_submit(args.muon_run, args.eff_run,
                        args.lumi_bins, args.n_replicas,
                        args.toy_eff_path, args.out_tag)


if __name__ == "__main__":
    main()
