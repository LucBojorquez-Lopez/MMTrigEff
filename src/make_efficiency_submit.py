#!/usr/bin/env python3
"""
Generate an HTCondor submit file for accumulate_efficiency.C.

Files are located under the hex-sharded EOS path:
  /eos/atlas/atlasgroupdisk/det-muon/dq2/rucio/data{YY}_13p6TeV/{HH}/{HH}/
Only physics_Main stream files are selected.

Usage:
    python3 make_efficiency_submit.py <run_number> [--year {25,26}]
                                      [--channels N]
                                      [--min-relbcid N] [--max-relbcid N]

Examples:
    python3 make_efficiency_submit.py 517009
    python3 make_efficiency_submit.py 517009 --channels 8
    python3 make_efficiency_submit.py 517009 --min-relbcid -2 --max-relbcid 2
    python3 make_efficiency_submit.py 517009 --channels 8 --min-relbcid -2 --max-relbcid 2

Output layout
─────────────
When ALL parameters are default (channels=16, no relBCID bounds):
  Outputs go directly under COATTO_DIR, same as the original script.
  Merged result: efficiency_{run}.root

When ANY parameter is non-default:
  All outputs nest under:
    changed_channels/ch{channels}/bcid_{min}_{max}/
  where unset relBCID bounds are labelled "none".
  Merged result: changed_channels/ch{N}/bcid_{lo}_{hi}/efficiency_{run}.root

The existing efficiency_{run}_files.txt is reused for XRootD URLs in the
non-default case (run the script without extra flags first if it does not exist).

After all jobs finish:
    # default:
    hadd efficiency_<run>.root partial_eff_<run>/efficiency_<run>_*.root
    # non-default:
    hadd changed_channels/ch<N>/bcid_<lo>_<hi>/efficiency_<run>.root \\
         changed_channels/ch<N>/bcid_<lo>_<hi>/partial_eff_<run>/efficiency_<run>_*.root
"""

import argparse
import subprocess
import sys
import os

COATTO_DIR       = "/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src"
EOS_DATA_DIR     = "/eos/user/l/lbojorqu/mmtrigstudies/coatto"
EOS_HOST         = "eosatlas.cern.ch"
EOS_ROOT         = "/eos/atlas/atlasgroupdisk/det-muon/dq2/rucio"
DEFAULT_CHANNELS = 16
SENTINEL_MIN     = -10000   # passed to C++ when --min-relbcid not set
SENTINEL_MAX     =  10000   # passed to C++ when --max-relbcid not set
DEFAULT_ETA_LO   = 1.3      # accumulate_efficiency.C's own default
DEFAULT_ETA_HI   = 2.7


# ── helpers ───────────────────────────────────────────────────────────────────

def bcid_label(v):
    """None → 'none', integer → its string representation."""
    return "none" if v is None else str(v)


def is_standard(channels, min_relbcid, max_relbcid, timeout, engines, eta_lo, eta_hi):
    return (channels == DEFAULT_CHANNELS and min_relbcid is None
            and max_relbcid is None and not timeout and not engines
            and eta_lo is None and eta_hi is None)


def cuts_label(timeout, engines):
    return f"{'engine' if engines else 'no_engine'}_{'timeout' if timeout else 'no_timeout'}"


def eta_label(eta_lo, eta_hi):
    """None,None -> '' (no extra path component, preserves existing paths for
    the common case); otherwise 'eta_{lo}_{hi}' so a narrowed eta cut never
    collides with the default [1.3,2.7) path."""
    if eta_lo is None and eta_hi is None:
        return ""
    lo = DEFAULT_ETA_LO if eta_lo is None else eta_lo
    hi = DEFAULT_ETA_HI if eta_hi is None else eta_hi
    return f"eta_{lo}_{hi}"


def changed_base(channels, min_relbcid, max_relbcid, timeout, engines, eta_lo, eta_hi):
    """Return the nested subdirectory path (relative to COATTO_DIR/changed_channels/)."""
    parts = [
        f"ch{channels}",
        f"bcid_{bcid_label(min_relbcid)}_{bcid_label(max_relbcid)}",
        cuts_label(timeout, engines),
    ]
    lbl = eta_label(eta_lo, eta_hi)
    if lbl:
        parts.append(lbl)
    return os.path.join(*parts)


def list_eos_files(run, data_tag):
    eos_base = f"{EOS_ROOT}/{data_tag}"
    pattern  = (f"{eos_base}/*/*/"
                f"{data_tag}.{run:08d}.physics_Main.merge.NTUP_MUTEST.*.1")
    result = subprocess.run(["bash", "-c", f"ls {pattern}"],
                            capture_output=True, text=True)
    if result.returncode != 0 or not result.stdout.strip():
        print(f"ERROR: no physics_Main files found for run {run} under {eos_base}")
        print(f"  Pattern tried: {pattern}")
        if result.stderr.strip():
            print(f"  stderr: {result.stderr.strip()}")
        sys.exit(1)
    return [p.strip() for p in result.stdout.strip().splitlines() if p.strip().endswith(".1")]


def read_existing_files_txt(run):
    """Parse the standard efficiency_{run}_files.txt → list of (file_idx, xrd_url)."""
    src = os.path.join(COATTO_DIR, f"efficiency_{run}_files.txt")
    if not os.path.exists(src):
        sys.exit(
            f"ERROR: {src} not found.\n"
            f"  Run 'python3 make_efficiency_submit.py {run}' first (no extra flags) "
            f"to generate it."
        )
    entries = []
    with open(src) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts   = [p.strip() for p in line.split(",", 2)]
            run_str = parts[0]
            xrd_url = parts[1]
            # file_idx: the suffix between run number and ".root" in the original outfile
            orig_outfile = parts[2]
            fname    = os.path.basename(orig_outfile)          # efficiency_{run}{idx}.root
            file_idx = fname.replace(".root", "").replace(f"efficiency_{run_str}", "")
            entries.append((file_idx, xrd_url))
    return entries


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_number", type=int)
    ap.add_argument("--year", type=int, choices=[25, 26], default=26,
                    help="data year (25 → data25_13p6TeV, 26 → data26_13p6TeV; default 26)")
    ap.add_argument("--channels", type=int, default=DEFAULT_CHANNELS,
                    help=f"± strip-channel window for ART hit matching (default {DEFAULT_CHANNELS})")
    ap.add_argument("--min-relbcid", type=int, default=None,
                    help="lower bound on ART hit relative BCID (inclusive); default: no cut")
    ap.add_argument("--max-relbcid", type=int, default=None,
                    help="upper bound on ART hit relative BCID (inclusive); default: no cut")
    ap.add_argument("--timeout", action="store_true",
                    help="exclude sectors where MMTP_l1a_timeout == 0")
    ap.add_argument("--engines", action="store_true",
                    help="exclude sectors where MMTP_l1a_engines == 65280")
    ap.add_argument("--eta-lo", type=float, default=None,
                    help=f"lower |eta| bound for the muon selection cut (default: {DEFAULT_ETA_LO}, no restriction)")
    ap.add_argument("--eta-hi", type=float, default=None,
                    help=f"upper |eta| bound for the muon selection cut (default: {DEFAULT_ETA_HI}, no restriction)")
    args = ap.parse_args()

    run          = args.run_number
    channels     = args.channels
    min_relbcid  = args.min_relbcid
    max_relbcid  = args.max_relbcid
    timeout      = 1 if args.timeout  else 0
    engines      = 1 if args.engines  else 0
    eta_lo       = args.eta_lo
    eta_hi       = args.eta_hi
    eta_lo_arg   = DEFAULT_ETA_LO if eta_lo is None else eta_lo
    eta_hi_arg   = DEFAULT_ETA_HI if eta_hi is None else eta_hi
    data_tag     = f"data{args.year:02d}_13p6TeV"

    standard = is_standard(channels, min_relbcid, max_relbcid, timeout, engines, eta_lo, eta_hi)

    # ── sentinels to pass to the C++ macro (no-op values when no filter) ──
    min_arg = min_relbcid if min_relbcid is not None else SENTINEL_MIN
    max_arg = max_relbcid if max_relbcid is not None else SENTINEL_MAX

    if standard:
        # ── original behaviour: list files from EOS, write under COATTO_DIR ──
        files = list_eos_files(run, data_tag)
        print(f"Found {len(files)} physics_Main files for run {run}")
        print(f"Channel window: ±{channels}  |  relBCID: no cut  (standard output paths)")

        partial_dir = os.path.join(EOS_DATA_DIR, f"partial_eff_{run}")
        log_dir     = os.path.join(COATTO_DIR,   f"logs_eff_{run}")
        os.makedirs(partial_dir, exist_ok=True)
        os.makedirs(log_dir,     exist_ok=True)

        files_txt = os.path.join(COATTO_DIR, f"efficiency_{run}_files.txt")
        with open(files_txt, "w") as ft:
            for path in files:
                fname    = path.split("/")[-1]
                file_idx = fname.split(".")[-2]
                xrd_url  = f"root://{EOS_HOST}/{path}"
                outfile  = os.path.join(partial_dir, f"efficiency_{run}{file_idx}.root")
                ft.write(f"{run}, {xrd_url}, {outfile}\n")

        sub_path = os.path.join(COATTO_DIR, f"efficiency_{run}.sub")
        with open(sub_path, "w") as f:
            f.write(f"""\
executable        = /afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/condor/run_efficiency.sh
arguments         = $(run) $(eos_file) $(outfile) 16 -10000 10000 {timeout} {engines}
output            = {log_dir}/$(ClusterID).$(ProcID).out
error             = {log_dir}/$(ClusterID).$(ProcID).err
log               = {log_dir}/condor_$(ClusterID).log
request_cpus      = 1
request_memory    = 4000
+JobFlavour       = "longlunch"
use_x509userproxy = true
x509userproxy     = /afs/cern.ch/user/l/lbojorqu/private/x509up

queue run, eos_file, outfile from {files_txt}
""")

        merged = os.path.join(EOS_DATA_DIR, f"efficiency_{run}.root")

    else:
        # ── non-default: nest under changed_channels/ch{N}/bcid_{lo}_{hi}/ ──
        entries   = read_existing_files_txt(run)
        sub_dir   = changed_base(channels, min_relbcid, max_relbcid, timeout, engines, eta_lo, eta_hi)
        # Large outputs (partials, merged root) go to EOS; condor control files
        # (.sub, logs, queue list) must stay on AFS for standard batch schedds.
        eos_base  = os.path.join(EOS_DATA_DIR, "changed_channels", sub_dir)
        afs_base  = os.path.join(COATTO_DIR,   "changed_channels", sub_dir)

        partial_dir = os.path.join(eos_base, f"partial_eff_{run}")
        log_dir     = os.path.join(afs_base, f"logs_eff_{run}")
        os.makedirs(partial_dir, exist_ok=True)
        os.makedirs(log_dir,     exist_ok=True)

        bcid_desc = (f"[{min_relbcid}, {max_relbcid}]"
                     if min_relbcid is not None or max_relbcid is not None
                     else "no cut")
        eta_desc = (f"[{eta_lo_arg}, {eta_hi_arg})"
                    if eta_lo is not None or eta_hi is not None
                    else "no restriction (default [1.3, 2.7))")
        print(f"Using existing files list for run {run} ({len(entries)} files)")
        print(f"Channel window: ±{channels}  |  relBCID: {bcid_desc}  |  |eta| cut: {eta_desc}")
        print(f"Data output   : {eos_base}")
        print(f"Condor files  : {afs_base}")

        files_txt = os.path.join(afs_base, f"efficiency_{run}_files.txt")
        with open(files_txt, "w") as ft:
            for file_idx, xrd_url in entries:
                outfile = os.path.join(partial_dir, f"efficiency_{run}{file_idx}.root")
                ft.write(f"{run}, {xrd_url}, {outfile}\n")

        sub_path = os.path.join(afs_base, f"efficiency_{run}.sub")
        with open(sub_path, "w") as f:
            f.write(f"""\
executable        = /afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/condor/run_efficiency.sh
arguments         = $(run) $(eos_file) $(outfile) {channels} {min_arg} {max_arg} {timeout} {engines} {eta_lo_arg} {eta_hi_arg}
output            = {log_dir}/$(ClusterID).$(ProcID).out
error             = {log_dir}/$(ClusterID).$(ProcID).err
log               = {log_dir}/condor_$(ClusterID).log
request_cpus      = 1
request_memory    = 4000
+JobFlavour       = "longlunch"
use_x509userproxy = true
x509userproxy     = /afs/cern.ch/user/l/lbojorqu/private/x509up

queue run, eos_file, outfile from {files_txt}
""")

        merged = os.path.join(eos_base, f"efficiency_{run}.root")

    print(f"\nSubmit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Watch with  : condor_q")
    print(f"Merge with  : hadd {merged} {partial_dir}/efficiency_{run}_*.root")


if __name__ == "__main__":
    main()
