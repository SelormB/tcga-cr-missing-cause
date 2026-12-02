#!/bin/bash
# Stage 2 on ALPINE: export LUSC, LUAD, HNSC and run the nonparametric EM analysis on each.
# Run from your Alpine home:   sbatch tcga_cr/slurm/04_apply_alpine.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=tcga_apply
#SBATCH --output=/home/%u/tcga_cr/logs/apply_%j.out
set -eo pipefail
export TCGA_OUT=/projects/$USER/tcga_cr TYPES=LUSC,LUAD,HNSC
export R_LIBS_USER=/projects/$USER/software/Rlib; mkdir -p $R_LIBS_USER
module load R 2>/dev/null || module load r 2>/dev/null || true
echo "using $(Rscript --version 2>&1 | head -1) at $(command -v Rscript)"
cd /home/$USER/tcga_cr
[ -f $TCGA_OUT/export/expr_HNSC.tsv.gz ] || Rscript -e 'L <- Sys.getenv("R_LIBS_USER"); .libPaths(c(L, .libPaths())); if (!requireNamespace("data.table", quietly = TRUE)) install.packages("data.table", lib = L, repos = "https://cloud.r-project.org"); cat("R libraries:", .libPaths(), "\n"); source("R/02_export.R")'
source /home/$USER/tcga_cr/slurm/env.sh
$PY -c "import numpy, pandas, scipy" 2>/dev/null || $PY -m pip install --quiet numpy pandas scipy
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for T in LUSC LUAD HNSC; do
  echo "================ $T"
  $PY py/04_apply.py --type $T
done
echo "DONE tcga_apply"
