#!/bin/bash
set -euo pipefail
if [[ ${TASK:-both} == search ]]; then exec bash matrix/search.sh; fi
export PATH=/usr/local/cuda/bin:$PATH PYTHONPATH="$PWD:/dg:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export DG_JIT_CACHE_DIR="$PWD/cache" NCCL_CUMEM_ENABLE=1
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export TRIALS="${TRIALS:-41}"
export SHAPES="${SHAPES:-256x512x8192,512x2048x8192,1024x4096x4096,2048x2048x2048,4096x4096x4096}"

if [[ ${TASK:-both} != mega ]]; then
    nvcc -arch=sm_107a -O3 -Xptxas=-v -cubin matrix/gemm.cu -o gemm.cubin
    python3 matrix/plan_gemm.py
    for seed in ${SEEDS:-301 302 303}; do
        SEED="$seed" GEMM_CSV="gemm-$seed.csv" python3 matrix/measure_gemm.py gemm.cubin candidates/*.cubin
    done
fi
if [[ ${TASK:-both} != gemm ]]; then
    nvcc -std=c++17 -arch=sm_107a -shared -Xcompiler=-fPIC matrix/graphs.cu -lcuda -o graphs.so
    for seed in ${SEEDS:-301 302 303}; do
        SEED="$seed" torchrun --standalone --nproc-per-node="${RANKS:-4}" matrix/mega.py
    done
fi
