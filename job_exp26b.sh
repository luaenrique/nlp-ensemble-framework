#!/bin/bash -l
#SBATCH --job-name=drift-exp26b
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# YELP completo (frozen kd5): binario + 5-classes, ss/1/2. Split por subset.
# Resumivel: re-submeter continua de onde parou.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
python experiments/26b-exp-final.py
echo "exp26b done"
