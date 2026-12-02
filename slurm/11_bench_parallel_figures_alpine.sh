#!/bin/bash
# Fair CPU baseline (64 single-core workers on one node), then all paper figures.
# Run AFTER the GPU and 1-core benchmarks exist:   sbatch tcga_cr/slurm/11_bench_parallel_figures_alpine.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --job-name=bench_par
#SBATCH --output=/home/%u/tcga_cr/logs/bench_par_%j.out
set -eo pipefail
source /home/$USER/tcga_cr/slurm/env.sh
export JAX_PLATFORMS=cpu TCGA_OUT=/projects/$USER/tcga_cr
cd /home/$USER/tcga_cr
python -c "import matplotlib" 2>/dev/null || python -m pip install --quiet matplotlib
python py/11_bench_parallel.py --workers 64 --reps 2
python py/12_figures.py
ls -l $TCGA_OUT/figures
echo "DONE bench_par + figures"
