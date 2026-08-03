#!/bin/bash
set -e

FILE=$1
OUTFILE=$2

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/diag_fake_trigger_crossings.py"

python3 "$SCRIPT" --worker --file "$FILE" --out-root "$OUTFILE"
