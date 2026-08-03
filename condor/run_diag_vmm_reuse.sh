#!/bin/bash
set -e

XRD_URL=$1
OUTFILE=$2
MUON_RUN=$3
LUMI_BINS=$4

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/diag_vmm_reuse_variance.py"

python3 "$SCRIPT" "$MUON_RUN" --worker --file "$XRD_URL" --out-root "$OUTFILE" \
    --lumi-bins "$LUMI_BINS"
