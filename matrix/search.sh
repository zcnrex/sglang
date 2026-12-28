#!/bin/bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export SHAPES="${SHAPES:-256x512x8192,512x2048x8192,1024x4096x4096,2048x2048x2048,4096x4096x4096}"
export TRIALS="${TRIALS:-31}"
nvcc -arch=sm_107a -O3 -Xptxas=-v -cubin matrix/gemm.cu -o gemm.cubin
python3 matrix/allocate.py
if [[ ${ATTENTION:-0} == 1 ]]; then
    python3 matrix/graph_heads.py gemm.sass --colors colors
    python3 matrix/allocate.py --transformer
fi
GEMM_CSV=registers.csv python3 matrix/measure_gemm.py gemm.cubin colors/*.cubin
if [[ ${ATTENTION:-0} == 1 ]]; then
    python3 matrix/choices.py --shortlist
    tiles=(tiles/shortlist/*.cubin)
else
    python3 matrix/tune.py
    tiles=(tiles/*.cubin)
fi
TRIALS=1 SHAPES=256x128x32,256x128x64,256x128x96 GEMM_CSV=edges.csv python3 matrix/measure_gemm.py "${tiles[@]}"
for seed in 501 502; do
    SEED="$seed" GEMM_CSV="tiles-$seed.csv" python3 matrix/measure_gemm.py "${tiles[@]}"
done
if [[ ${ATTENTION:-0} == 1 ]]; then
    python3 matrix/choices.py --build
    exit 0
fi
python3 matrix/pipeline.py
if [[ ${SPACING_ONLY:-0} == 1 ]]; then
    SEED=503 GEMM_CSV=pipeline.csv python3 matrix/measure_gemm.py tiles/tile-32-32-2-3.cubin pipeline/*-[148].cubin
    exit 0
fi
for seed in 503 504; do
    SEED="$seed" GEMM_CSV="pipeline-$seed.csv" python3 matrix/measure_gemm.py tiles/tile-32-32-2-3.cubin pipeline/*.cubin
done
python3 matrix/select_tiles.py
