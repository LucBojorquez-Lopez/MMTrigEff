#!/bin/bash
set -e

FILE=$1
OUTFILE=$2
RUN=$3
GRIDS_PATH=$4

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/cluster_poisson_check.py"

python3 "$SCRIPT" "$RUN" --worker --file "$FILE" --out-root "$OUTFILE" --grids-path "$GRIDS_PATH"
