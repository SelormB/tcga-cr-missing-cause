#!/bin/bash
# Collect the aggregate results, figures and software versions into one archive for the repository.
# Run on the login node (no sbatch):   bash tcga_cr/slurm/13_collect_results.sh
# Writes /projects/$USER/tcga_cr/repo_results.tar.gz (aggregate results only; no patient-level data).
set -eo pipefail
O=/projects/$USER/tcga_cr; S=$(mktemp -d); R=$S/results
mkdir -p $R/tcga $R/simulation/settings $R/ml/sim $R/ml/tcga $R/benchmark $R/figures
cp $O/summary_by_cancer.csv $O/summary_by_cancer.txt $R/
for T in LUSC LUAD HNSC; do
  mkdir -p $R/tcga/$T
  cp $O/results/$T/{report.txt,sensitivity.csv,top_genes_EM.csv,top_gene_cif.csv,genes_EM.csv,genes_CENSOR.csv} $R/tcga/$T/
done
cp $O/sim/sim_summary.csv $O/sim/sim_summary.txt $O/sim/truth.csv $R/simulation/
cp $O/sim/n*.csv $R/simulation/settings/
for m in sim tcga; do cp $O/ml2/$m/{ml_summary.txt,ml_results.csv,calibration_deciles.csv} $R/ml/$m/; done
cp $O/ml2/sim/selection.csv $R/ml/sim/
cp $O/bench/{bench_gpu.csv,bench_cpu1.csv,bench_cpu64par.csv,bench_summary_fair.csv} $R/benchmark/
cp $O/figures/* $R/figures/
# software versions
source /home/$USER/tcga_cr/slurm/env.sh >/dev/null
{ echo "== Python"; python -c "import sys, numpy, scipy, pandas, jax, matplotlib; print(sys.version.split()[0]); [print(m.__name__, m.__version__) for m in (numpy, scipy, pandas, jax, matplotlib)]"
  echo "== R"; export PATH=/curc/sw/install/R/4.4.0/bin:$PATH
  Rscript -e '.libPaths(c("/projects/'$USER'/software/R_libs/4.4.0", .libPaths())); cat(R.version.string, "\n"); for (p in c("survival","data.table","readxl","randomForestSRC")) cat(p, as.character(packageVersion(p)), "\n")'
} > $R/software_versions.txt 2>&1 || true
# checksums of the downloaded GDC files
( cd $O/raw && sha256sum * ) > $R/gdc_files.sha256
tar -czf $O/repo_results.tar.gz -C $S results
ls -lh $O/repo_results.tar.gz; cat $R/software_versions.txt; cat $R/gdc_files.sha256
rm -rf $S
