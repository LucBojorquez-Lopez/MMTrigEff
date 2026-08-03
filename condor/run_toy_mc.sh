#!/bin/bash
set -e

FILE=$1
OUTROOT=$2
RUN=$3
EFF_RUN=$4
LUMI_BINS=$5
N_REPLICAS=$6
TOY_EFF=$7

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/toy_mc.py"

TOY_EFF_FLAG=""
if [ -n "$TOY_EFF" ] && [ "$TOY_EFF" != "NONE" ]; then
    TOY_EFF_FLAG="--toy-eff-path $TOY_EFF"
fi

python3 "$SCRIPT" "$RUN" --worker --file "$FILE" --out-root "$OUTROOT" \
    --run "$EFF_RUN" --lumi-bins "$LUMI_BINS" --n-replicas "$N_REPLICAS" $TOY_EFF_FLAG
