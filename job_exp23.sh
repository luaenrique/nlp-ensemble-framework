#!/bin/bash -l
#SBATCH --job-name=drift-exp23
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# airbnb 200k (stream inteiro) × k_drift {3,5}, frozen, só airbnb-ss.
# Saídas em experiment23_airbnb200k_kd35/. Resumível (re-submeter continua).

source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
python experiments/23-exp-final.py

echo "exp23 done"
