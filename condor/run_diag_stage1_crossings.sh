#!/bin/bash
set -e

FILE=$1
OUTFILE=$2
MUON_RUN=$3

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/diag_stage1_crossings.py"

python3 "$SCRIPT" "$MUON_RUN" --worker --file "$FILE" --out-root "$OUTFILE"
