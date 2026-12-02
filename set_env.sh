#!/usr/bin/env bash
# export HGCN_HOME=$(pwd)
# export LOG_DIR="$HGCN_HOME/logs"
# export PYTHONPATH="$HGCN_HOME:$PYTHONPATH"
# export DATAPATH="$HGCN_HOME/data"
# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda-9.0/lib64
# source activate hgcn  # replace with source hgcn/bin/activate if you used a virtualenv


#!/usr/bin/env bash

# HGCN project directory
export HGCN_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Project directories
export LOG_DIR="$HGCN_HOME/logs"
export DATAPATH="$HGCN_HOME/data"

# Python imports
export PYTHONPATH="$HGCN_HOME${PYTHONPATH:+:$PYTHONPATH}"

# Conda environment
if [[ "${CONDA_DEFAULT_ENV:-}" != "hgcn" ]]; then
    echo "Please activate the hgcn Conda environment first:"
    echo "conda activate hgcn"
    return 1 2>/dev/null || exit 1
fi
