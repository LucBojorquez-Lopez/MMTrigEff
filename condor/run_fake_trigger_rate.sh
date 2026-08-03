#!/bin/bash
set -e

XRD_URL=$1
OUTFILE=$2
GRIDS_PATH=$3
LUMI_ARG=$4
THRESHOLD=$5

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/fake_trigger_rate.py"

python3 "$SCRIPT" --worker --file "$XRD_URL" --out-root "$OUTFILE" \
    --grids-path "$GRIDS_PATH" \
    --lumis "$LUMI_ARG" --threshold "$THRESHOLD"
