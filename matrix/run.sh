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
    if [[ ${MEGA_STUDY:-} == joint ]]; then
        if [[ -n ${DG_MEGA_MOE_TILES:-} || ${RANKS:-4} != 4 ]]; then
            echo "Expected EP4 and no external tile override" >&2
            exit 1
        fi
        if [[ -e variants ]]; then
            echo "Run the joint experiment in a fresh directory" >&2
            exit 1
        fi
        export TOKENS="${TOKENS:-8,64,256,768,896,1024,1152,1280,4096}"
    fi
    if [[ ${MEGA_STUDY:-} == joint && ${JOINT:-} == repeat ]]; then
        export JOINT_PLAN=matrix/post.json
        for seed in 891 892 893; do
            JOINT=transfer TOKENS=8,256,896 SEED="$seed" TRIALS=31 torchrun --standalone --nproc-per-node=4 matrix/mega.py
        done
        python3 matrix/joint_policy.py compose --plan "$JOINT_PLAN" mega-{891,892,893}.csv > transfer.json
        export JOINT_PLAN=transfer.json JOINT=validate SEEDS="901 902 903 904 905" TRIALS=41
    fi
    if [[ ${MEGA_STUDY:-} == joint && ${JOINT:-} == finish ]]; then
        export JOINT_PLAN=matrix/activation.json
        for seed in 871 872 873; do
            JOINT=post TOKENS=8,256,768,1024 SEED="$seed" TRIALS=25 torchrun --standalone --nproc-per-node=4 matrix/mega.py
        done
        python3 matrix/joint_policy.py compose --plan "$JOINT_PLAN" mega-{871,872,873}.csv > post.json
        export JOINT_PLAN=post.json JOINT=validate SEEDS="881 882 883 884 885" TRIALS=41
    fi
    if [[ ${MEGA_STUDY:-} == joint && ${JOINT:-} == activation ]]; then
        export JOINT_PLAN=matrix/extended.json
        for seed in 851 852 853; do
            JOINT=balance TOKENS=8,256,768 SEED="$seed" TRIALS=31 torchrun --standalone --nproc-per-node=4 matrix/mega.py
        done
        python3 matrix/joint_policy.py compose --plan "$JOINT_PLAN" mega-{851,852,853}.csv > activation.json
        export JOINT_PLAN=activation.json JOINT=validate SEEDS="861 862 863" TRIALS=41
    fi
    if [[ ${MEGA_STUDY:-} == joint && ${JOINT:-} == extend ]]; then
        export JOINT_PLAN=matrix/final.json
        for seed in 831 832 833; do
            JOINT=compose TOKENS=8,256,1024,4096 SEED="$seed" TRIALS=31 torchrun --standalone --nproc-per-node=4 matrix/mega.py
        done
        python3 matrix/joint_policy.py compose --plan "$JOINT_PLAN" mega-{831,832,833}.csv > extended.json
        export JOINT_PLAN=extended.json JOINT=validate SEEDS="841 842 843" TRIALS=41
    fi
    if [[ ${MEGA_STUDY:-} == joint && ${JOINT:-} == confirm ]]; then
        if [[ -z ${JOINT_PLAN:-} ]]; then
            python3 matrix/joint_policy.py lock mega-{805..810}.csv > finalists.json
            export JOINT_PLAN=finalists.json
        fi
        for seed in 811 812 813; do
            JOINT=refine SEED="$seed" TRIALS=31 torchrun --standalone --nproc-per-node=4 matrix/mega.py
        done
        python3 matrix/joint_policy.py refine --plan "${JOINT_PLAN:?}" mega-{811,812,813}.csv > final.json
        export JOINT_PLAN=final.json JOINT=validate SEEDS="821 822 823" TRIALS=41
    fi
    for seed in ${SEEDS:-301 302 303}; do
        SEED="$seed" torchrun --standalone --nproc-per-node="${RANKS:-4}" matrix/mega.py
    done
fi
