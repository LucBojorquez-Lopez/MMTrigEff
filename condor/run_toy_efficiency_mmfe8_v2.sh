#!/bin/bash
set -e

FILE=$1
OUTROOT=$2
MUON_RUN=$3
LUMI_ARG=$4
GRIDS_PATH=$5

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/toy_efficiency_mmfe8_v2.py"

if [ "$LUMI_ARG" = "OWNLUMI" ]; then
    LUMI_FLAG="--use-own-lumi"
else
    LUMI_FLAG="--target-lumi $LUMI_ARG"
fi

python3 "$SCRIPT" "$MUON_RUN" --worker --file "$FILE" --out-root "$OUTROOT" \
    $LUMI_FLAG --grids-path "$GRIDS_PATH"
