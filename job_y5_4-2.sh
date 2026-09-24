#!/bin/bash -l
#SBATCH --job-name=drift-y5-4-2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Roda SO o combo yelp5-4-2 (5-classe, subset 4). Escreve so em
# experiment26_yelp_kd5/yelp5-4-2/ -> nao conflita com outros jobs yelp5
# desde que nenhum outro job toque o subset 4. (y5b foi movido p/ subset 3.)
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
export Y5_COMBO=yelp5-4-2
python experiments/26y5one-exp-final.py
echo "y5 4-2 done"
