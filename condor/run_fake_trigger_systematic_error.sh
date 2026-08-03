#!/bin/bash
set -e

IDX=$1
UNIVERSES_PER_JOB=$2

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh
export PBEAST_SERVER_HTTPS_PROXY="atlasgw.cern.ch:3128"

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/fake_trigger_systematic_error.py"
OUT_DIR="/eos/user/l/lbojorqu/mmtrigstudies/coatto"

SEED_OFFSET=$((IDX * UNIVERSES_PER_JOB))

python3 "$SCRIPT" --n-universes "$UNIVERSES_PER_JOB" --seed-offset "$SEED_OFFSET" \
    --out "$OUT_DIR/fake_trigger_systematic_error_516999_part${IDX}.npz"
