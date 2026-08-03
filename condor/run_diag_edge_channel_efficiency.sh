#!/bin/bash
set -e

RUN=$1
EOS_FILE=$2
OUTFILE=$3
ALLOWED_LB_FILE=$4
CHANNELS=${5:-16}
MIN_BCID=${6:--5}
MAX_BCID=${7:-5}
TIMEOUT=${8:-1}
ENGINES=${9:-1}
ETA_LO=${10:-1.3}
ETA_HI=${11:-2.7}

source /cvmfs/atlas.cern.ch/repo/sw/tdaq/tdaq/tdaq-12-00-00/installed/setup.sh

MACRO="/afs/cern.ch/user/l/lbojorqu/mmtrigstudies/MMTrigEff/src/diag_edge_channel_efficiency.C"
root -l -b -q "${MACRO}(${RUN}, \"${EOS_FILE}\", \"${OUTFILE}\", ${CHANNELS}, ${MIN_BCID}, ${MAX_BCID}, ${TIMEOUT}, ${ENGINES}, ${ETA_LO}, ${ETA_HI}, \"${ALLOWED_LB_FILE}\")"
