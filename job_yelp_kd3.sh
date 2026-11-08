#!/bin/bash -l
#SBATCH --job-name=yelp-kd3
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# exp-28 (yelp com k_drift=3). JOB ARRAY: cada tarefa roda UM stream.
# Nao submeta direto; use ./submit_yelp_kd3.sh, que ja monta o array e encadeia
# a agregacao com --dependency.
#
# Cada tarefa escreve so em experiment28_yelp_kd3/<COMBO>/ e num summary proprio,
# entao as tarefas do array nao brigam entre si. Resumivel: per_window existente
# e pulado, re-submeter continua de onde parou.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/

# os 28 streams de yelp que existem em disco (yelp-2-ss nao existe)
COMBOS=(
  yelp-1-ss  yelp-3-ss  yelp-4-ss  yelp-5-ss
  yelp-1-1   yelp-2-1   yelp-3-1   yelp-4-1   yelp-5-1
  yelp-1-2   yelp-2-2   yelp-3-2   yelp-4-2   yelp-5-2
  yelp5-1-ss yelp5-3-ss yelp5-4-ss yelp5-5-ss
  yelp5-1-1  yelp5-2-1  yelp5-3-1  yelp5-4-1  yelp5-5-1
  yelp5-1-2  yelp5-2-2  yelp5-3-2  yelp5-4-2  yelp5-5-2
)
COMBO="${COMBOS[$SLURM_ARRAY_TASK_ID]}"
export COMBO

if [ -z "$COMBO" ]; then
  echo "indice $SLURM_ARRAY_TASK_ID fora da lista (${#COMBOS[@]} combos)"; exit 1
fi

echo "[$(date)] array task $SLURM_ARRAY_TASK_ID -> COMBO=$COMBO"
echo "  seeds=${EXP28_SEEDS:-default}  full_grid=${EXP28_FULL_GRID:-0}"
echo "  windows=${EXP28_WINDOWS:-default}  selection=${EXP28_SELECTION:-default}"
echo "  metrics=${EXP28_METRICS:-default}  encoder=${EXP28_ENCODER:-default}"
python experiments/28-yelp-kd3.py
echo "[$(date)] $COMBO done"
