#!/bin/bash -l
#SBATCH --job-name=drift-exp23b
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# exp-23 parte b (subset split). Compartilha RESULTS_DIR com as outras 2 cópias;
# summary por-cópia. Resumível.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
python experiments/23b-exp-final.py
echo "exp23b done"
