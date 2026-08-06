#!/bin/bash -l
#SBATCH --job-name=drift-exp24
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# tech_non_tech × k_drift {3,5}, frozen. Arquivo único, ~2-3h. Uma run só.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
python experiments/24-exp-final.py
echo "exp24 done"
