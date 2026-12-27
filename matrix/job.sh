#!/bin/bash
#SBATCH --job-name=lwsp-matrix
#SBATCH --time=00:12:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=4
#SBATCH --output=matrix-%j.log
set -eu
mounts="$PWD:/work"
if [[ -n ${DG_PACKAGE:-} ]]; then
    mounts+=",$DG_PACKAGE:/dg:ro"
fi
srun -n1 --container-image="${IMAGE:?}" --container-mounts="$mounts" --container-workdir=/work bash matrix/run.sh
