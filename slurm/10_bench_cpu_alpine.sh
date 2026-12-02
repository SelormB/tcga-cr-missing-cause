#!/bin/bash
# CPU timing of the same code: a full 64-core node, then one core. Run: sbatch tcga_cr/slurm/10_bench_cpu_alpine.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=bench_cpu
#SBATCH --output=/home/%u/tcga_cr/logs/bench_cpu_%j.out
set -eo pipefail
source /home/$USER/tcga_cr/slurm/env.sh
export JAX_PLATFORMS=cpu TCGA_OUT=/projects/$USER/tcga_cr
cd /home/$USER/tcga_cr
python py/10_benchmark.py --label cpu64 --batch 64 --nbatch 1
C0=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c $C0 python py/10_benchmark.py --label cpu1 --batch 2 --nbatch 2
echo "DONE bench_cpu"
