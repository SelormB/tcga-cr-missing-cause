# Sourced by the job scripts: puts the project's conda environment first on PATH without relying
# on 'module load' (conda modules are sometimes missing on compute nodes).
# Environment name: $ENV_NAME, default tcga_cr (create it from environment.yml); falls back to 'shadow'.
ENV_DIR=""
for name in ${ENV_NAME:-tcga_cr} shadow; do
  for d in /projects/$USER/software/conda/envs/$name $HOME/.conda/envs/$name /projects/$USER/.conda/envs/$name; do
    [ -x "$d/bin/python" ] && { ENV_DIR=$d; break 2; }
  done
done
if [ -z "$ENV_DIR" ]; then
  module load miniforge 2>/dev/null || module --ignore_cache load miniforge 2>/dev/null || true
  if command -v conda >/dev/null; then
    eval "$(conda shell.bash hook)"; conda activate ${ENV_NAME:-tcga_cr} && ENV_DIR=$CONDA_PREFIX
  fi
fi
if [ -z "$ENV_DIR" ] || [ ! -x "$ENV_DIR/bin/python" ]; then
  echo "ERROR: cannot find the conda environment (see environment.yml)"; exit 1
fi
export PATH=$ENV_DIR/bin:$PATH CONDA_PREFIX=$ENV_DIR
PY=$ENV_DIR/bin/python
echo "using python: $PY"
