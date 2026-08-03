"""
Save per-LB instantaneous luminosity for a given run to a CSV file.

Usage:
    python3 save_LB_lumi.py <run_number> [output_file] [--min-lb N] [--max-lb N]

Pass --min-lb/--max-lb to keep only an inner range of good LBs (e.g. to
exclude ramp-up/ramp-down or otherwise bad LBs at the edges of the run).

Output columns:
    lb_number      - luminosity block index
    inst_lumi      - average instantaneous luminosity over the LB (mu-barn^-1 s^-1)
    inst_lumi_err  - 2% fractional uncertainty on inst_lumi (from 2025 ATLAS lumi paper)
    int_lumi       - integrated luminosity over the LB: inst_lumi * duration_s (mu-barn^-1)
    duration_s     - LB duration in seconds
    start_unix     - LB start time as Unix timestamp (seconds)
    end_unix       - LB end time as Unix timestamp (seconds)

The CSV can be read in a ROOT macro with TTree::ReadFile or a manual loop.
"""

import argparse
import csv
from datetime import timezone

from cool_interface.cool_lumi_data import CoolDataLumi
from cool_interface.db_connection_controller import DBConnectionController


def save_lb_lumi(run_number: int, output_path: str, min_lb: int = None, max_lb: int = None):
    db_controller = DBConnectionController()
    lumi_data = CoolDataLumi(db_controller, run_number)

    if lumi_data.lb_times is None:
        print(f"No lumi-block data found for run {run_number}.")
        db_controller.CloseAll()
        return

    n_written = 0
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lb_number", "inst_lumi", "inst_lumi_err", "int_lumi", "duration_s", "start_unix", "end_unix"])
        for lb in lumi_data.lb_times:
            if min_lb is not None and lb.lb_number < min_lb:
                continue
            if max_lb is not None and lb.lb_number > max_lb:
                continue
            start = lb.interval.start_time
            end = lb.interval.end_time
            duration = (end - start).total_seconds()
            start_unix = start.replace(tzinfo=timezone.utc).timestamp()
            end_unix = end.replace(tzinfo=timezone.utc).timestamp()
            writer.writerow([lb.lb_number, lb.inst_lumi, f"{0.02 * lb.inst_lumi:.6f}",
                             f"{lb.inst_lumi * duration:.6f}",
                             f"{duration:.3f}", f"{start_unix:.3f}", f"{end_unix:.3f}"])
            n_written += 1

    db_controller.CloseAll()
    print(f"Saved {n_written} LBs for run {run_number} to {output_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_number", type=int)
    ap.add_argument("output_file", nargs="?", default=None)
    ap.add_argument("--min-lb", type=int, default=None, help="drop LBs below this number")
    ap.add_argument("--max-lb", type=int, default=None, help="drop LBs above this number")
    args = ap.parse_args()

    out = args.output_file or f"lumi_{args.run_number}.csv"
    save_lb_lumi(args.run_number, out, args.min_lb, args.max_lb)
