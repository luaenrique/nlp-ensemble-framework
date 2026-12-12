#!/bin/bash -l
#SBATCH --job-name=drift-exp20
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Meu método (LoRA + MMD/JSD + convex hull). Roda o grid do DATASETS no topo
# do 20-exp-final.py. É RESUMÍVEL: cada run pula se o per_window CSV já existe,
# então se o job estourar as 12h, basta re-submeter que ele continua de onde parou.

source /opt/conda/etc/profile.d/conda.sh
conda activate /home/lua.enrique/.conda/envs/meu-ambiente
cd ~/nlp-ensemble-framework/
python experiments/20-exp-final.py

echo "exp20 done"
