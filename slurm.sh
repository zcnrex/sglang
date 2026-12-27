#!/bin/bash
#SBATCH --job-name=lwsp-sass
#SBATCH --time=00:08:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --output=run-%j.log
set -eu
export HOLDOUT=${HOLDOUT:-0}
srun -n1 --container-image="${IMAGE:?set IMAGE to a CUDA development image}" \
    --container-env=HOLDOUT --container-mounts="$PWD:/work" --container-workdir=/work bash repeat.sh
