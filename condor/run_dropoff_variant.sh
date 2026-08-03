#!/bin/bash
set -e

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh
export PBEAST_SERVER_HTTPS_PROXY="atlasgw.cern.ch:3128"

SCRIPT="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/dropoff_variant.py"

python3 "$SCRIPT" --lumis 20000,50000,75000
