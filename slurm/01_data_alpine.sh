#!/bin/bash
# Stage 1 on ALPINE (CU Boulder): download TCGA (open access) + build the analysis files.
# Run from your Alpine home:   sbatch tcga_cr/slurm/01_data_alpine.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=tcga_data
#SBATCH --output=/home/%u/tcga_cr/logs/data_%j.out
set -eo pipefail
# R: the cluster module if there is one, otherwise the R inside the project's conda environment
module load R 2>/dev/null || module load r 2>/dev/null || true
if ! command -v Rscript >/dev/null; then source /home/$USER/tcga_cr/slurm/env.sh; fi
command -v Rscript >/dev/null || { echo "ERROR: no R found (load an R module or install R in the conda environment)"; exit 1; }
echo "using $(Rscript --version 2>&1 | head -1) at $(command -v Rscript)"
export R_LIBS_USER=/projects/$USER/software/Rlib; mkdir -p $R_LIBS_USER
export TCGA_OUT=/projects/$USER/tcga_cr; mkdir -p $TCGA_OUT
cd /home/$USER/tcga_cr
Rscript -e 'L<-Sys.getenv("R_LIBS_USER"); .libPaths(c(L,.libPaths())); for (p in c("survival","data.table","readxl","glmnet")) if (!requireNamespace(p,quietly=TRUE)) install.packages(p,lib=L,repos="https://cloud.r-project.org",Ncpus=4); for (p in c("survival","data.table","readxl","glmnet")) cat(p, as.character(packageVersion(p)), "\n")'
Rscript R/01_data.R
echo "DONE tcga_data"
