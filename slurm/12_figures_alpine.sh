#!/bin/bash
# Re-run the TCGA analysis (same seeds, same results; gene files now carry unique gene ids) and
# redraw all figures.   Run: sbatch tcga_cr/slurm/12_figures_alpine.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=tcga_figs
#SBATCH --output=/home/%u/tcga_cr/logs/figs_%j.out
set -eo pipefail
source /home/$USER/tcga_cr/slurm/env.sh
export TCGA_OUT=/projects/$USER/tcga_cr OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /home/$USER/tcga_cr
for T in LUSC LUAD HNSC; do python py/04_apply.py --type $T > $TCGA_OUT/results/run_$T.log; grep -A6 "3. Genome" $TCGA_OUT/results/$T/report.txt; done
python py/12_figures.py
echo "DONE tcga_figs"
