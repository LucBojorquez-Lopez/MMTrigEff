#!/bin/bash
set -e

XRD_URL=$1
OUTFILE=$2
RUN=$3

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/cluster_size_check.py"

python3 "$SCRIPT" "$RUN" --worker --file "$XRD_URL" --out-root "$OUTFILE"
