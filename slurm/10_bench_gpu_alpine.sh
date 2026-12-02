#!/bin/bash
# GPU timing of the simulation code (A100 slice). Run: sbatch tcga_cr/slurm/10_bench_gpu_alpine.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=bench_gpu
#SBATCH --output=/home/%u/tcga_cr/logs/bench_gpu_%j.out
set -eo pipefail
source /home/$USER/tcga_cr/slurm/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false TCGA_OUT=/projects/$USER/tcga_cr
nvidia-smi --query-gpu=name,memory.total --format=csv
cd /home/$USER/tcga_cr
python py/10_benchmark.py --label gpu --batch 20 --nbatch 5
