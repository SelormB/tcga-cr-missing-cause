#!/bin/bash
# Machine-learning part on ALPINE (CPU): competing-risks random survival forests,
# simulation (true causes known) and TCGA (LUSC, LUAD, HNSC; 5-fold cross-validation).
# Run from your Alpine home:   sbatch tcga_cr/slurm/07_ml_alpine.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --job-name=tcga_ml
#SBATCH --output=/home/%u/tcga_cr/logs/ml_%j.out
set -eo pipefail
export TCGA_OUT=/projects/$USER/tcga_cr R_LIBS_USER=/projects/$USER/software/Rlib JAX_PLATFORMS=cpu
module load R 2>/dev/null || module load r 2>/dev/null || true
source /home/$USER/tcga_cr/slurm/env.sh
cd /home/$USER/tcga_cr
# ml2: repeated 5-fold cross-validation (5 x 5) for TCGA; 3- and 5-year horizons; calibration
[ -f $TCGA_OUT/ml2/tcga/HNSC-r5f5__eval.csv ] || $PY py/07_ml_prep.py --mode tcga
[ -f $TCGA_OUT/ml2/sim/selection.csv ]        || $PY py/07_ml_prep.py --mode sim
Rscript R/08_ml_rsf.R $TCGA_OUT/ml2/sim
Rscript R/08_ml_rsf.R $TCGA_OUT/ml2/tcga
echo "================ SIMULATION";  $PY py/09_ml_eval.py sim
echo "================ TCGA";        $PY py/09_ml_eval.py tcga
echo "DONE tcga_ml"
