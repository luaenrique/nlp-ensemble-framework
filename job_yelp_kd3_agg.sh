#!/bin/bash -l
#SBATCH --job-name=yelp-kd3-agg
#SBATCH --gres=gpu:0
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Roda DEPOIS que todas as tarefas do array terminarem (--dependency=afterok).
# So le CSV e parquet, nao precisa de GPU.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/

echo "[$(date)] consolidando exp-28 (yelp kd3)"
# listas chegam com '+' porque --export do SLURM nao lida bem com espacos
# nem com virgulas dentro de um valor. Converte aqui.
unplus() { echo "$1" | tr '+' ' '; }
ENC=$(unplus "${EXP28_AGG_ENCODERS:-jina-v2}")
WIN=$(unplus "${EXP28_AGG_WINDOWS:-100}")
SEL=$(unplus "${EXP28_AGG_SELECTIONS:-convex_hull}")
MET=$(unplus "${EXP28_AGG_METRICS:-jsd}")
SDS=$(unplus "${EXP28_AGG_SEEDS:-0+1+2+3+4}")
echo "  encoders=$ENC | windows=$WIN | selections=$SEL | metrics=$MET | seeds=$SDS"

python experiments/compare_thesis.py \
  --exp-dir experiment28_yelp_kd3 \
  --bench-dir ../benchmarking-approaches-fine-tuning-stream \
  --detector rolling_kd3 \
  --encoders $ENC \
  --windows $WIN \
  --selections $SEL \
  --metrics $MET \
  --seeds $SDS

echo "[$(date)] pronto -> experiment28_yelp_kd3/comparison_thesis/summary_thesis.csv"
