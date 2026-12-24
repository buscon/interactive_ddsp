#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Records a Sentire sound headless with record_sentire.scd (see docs/RECORDING.md).
# Usage: record_sentire.sh <Sentire folder> <output folder>
# Settings: RECORD_SOUND, RECORD_KEY, RECORD_TAKES, RECORD_SECONDS, RECORD_PORT.
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 <Sentire folder> <output folder>" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
SENTIRE_DIR="$(cd "$1" && pwd)"
RECORD_FOLDER="$(realpath -m "$2")"
export SENTIRE_DIR RECORD_FOLDER

# nn.ar: one libtorch thread; scsynth inherits this from sclang
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# connect to no sound card port, so nothing reaches the speakers
export SC_JACK_DEFAULT_OUTPUTS="${SC_JACK_DEFAULT_OUTPUTS:-none:none}"
export SC_JACK_DEFAULT_INPUTS="${SC_JACK_DEFAULT_INPUTS:-none:none}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"

limit=$(( ${RECORD_TAKES:-20} * (${RECORD_SECONDS:-60} + 20) + 300 ))
exec timeout "$limit" sclang "$here/record_sentire.scd"
