#!/bin/bash
# Full simulation study on an Alpine A100 slice. Each job runs ~38 minutes, saves every finished
# setting, and resubmits itself until all 54 settings are done. Then it writes the summary.
# Run from your Alpine home:   sbatch tcga_cr/slurm/05_sim_gpu_alpine.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=tcga_sim
#SBATCH --output=/home/%u/tcga_cr/logs/sim_%j.out
set -o pipefail
source /home/$USER/tcga_cr/slurm/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false TCGA_OUT=/projects/$USER/tcga_cr
nvidia-smi --query-gpu=name,memory.total --format=csv
cd /home/$USER/tcga_cr
python py/05_sim_gpu.py --reps 500 --batch 20 --B 200 --minutes 36
rc=$?
if [ $rc -eq 2 ]; then
  echo "resubmitting to continue"; sbatch slurm/05_sim_gpu_alpine.sh || echo "could not resubmit: run  sbatch tcga_cr/slurm/05_sim_gpu_alpine.sh  again"
elif [ $rc -eq 0 ]; then
  python py/06_sim_summary.py $TCGA_OUT/sim
fi
