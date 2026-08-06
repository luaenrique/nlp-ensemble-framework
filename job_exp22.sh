#!/bin/bash -l
#SBATCH --job-name=drift-exp22
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Teste k_drift=3 (Shewhart 3σ) vs. exp-20 (k_drift=5). Detector frozen (o que ganhou).
# Só nos -ss (cenário justo). Saídas em experiment22_kw1_kd3/. Resumível.

source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
python experiments/22-exp-final.py

echo "exp22 done"
