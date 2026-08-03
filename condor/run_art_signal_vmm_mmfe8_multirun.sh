#!/bin/bash
set -e

FILE=$1
OUTROOT=$2
RUN=$3

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/art_signal_vmm_mmfe8_multirun.py"
python3 "$SCRIPT" --worker --file "$FILE" --out-root "$OUTROOT" --run "$RUN"
