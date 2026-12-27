#!/bin/bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvcc -V
nvidia-smi --query-gpu=name,compute_cap --format=csv
python3 -c "import numpy; print(numpy.__version__)"
nvcc -O3 -std=c++17 -arch=sm_107a timing.cu -lcuda -o timing
if [[ ${HOLDOUT:-0} == 1 ]]; then
    seeds=(179 431 659 883)
else
    seeds=(901 902 903 904)
    export GRAPH_SEED=179
    python3 cases.py
fi
for seed in "${seeds[@]}"; do
    if [[ ${HOLDOUT:-0} == 1 ]]; then
        export GRAPH_SEED=$seed
        python3 cases.py
    fi
    export SEED=$seed
    export NO_REUSE=$((seed == 904))
    echo "seed=$SEED no_reuse=$NO_REUSE"
    python3 -u compare.py
    ./timing
    mkdir -p "samples/$seed"
    cp timings.csv schedules.csv "samples/$seed/"
    python3 summarize.py
done
if [[ ${HOLDOUT:-0} == 1 ]]; then
    python3 summarize.py --fresh-only samples/431 samples/659 samples/883
else
    python3 summarize.py samples/901 samples/902 samples/903
fi
