#!/bin/bash -l
#SBATCH --job-name=drift-y5c
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# YELP 5-CLASSES só (frozen kd5), roda em paralelo ao binario (26-exp). Resumivel.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
python experiments/26y5c-exp-final.py
echo "y5c done"
