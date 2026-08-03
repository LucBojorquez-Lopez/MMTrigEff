#!/bin/bash
set -e

RUN=$1
EOS_FILE=$2
OUTFILE=$3
CHANNELS=${4:-16}
MIN_BCID=${5:--10000}
MAX_BCID=${6:-10000}
TIMEOUT=${7:-0}
ENGINES=${8:-0}
ETA_LO=${9:-1.3}
ETA_HI=${10:-2.7}

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

MACRO="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/accumulate_efficiency.C"
root -l -b -q "${MACRO}(${RUN}, \"${EOS_FILE}\", \"${OUTFILE}\", ${CHANNELS}, ${MIN_BCID}, ${MAX_BCID}, ${TIMEOUT}, ${ENGINES}, ${ETA_LO}, ${ETA_HI})"
