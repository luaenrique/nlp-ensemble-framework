#!/bin/bash -l
#SBATCH --job-name=drift-26fill
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Preenche APENAS o combo binario faltante: yelp-4-2 (subset 4, class shift).
# Escreve so em experiment26_yelp_kd5/yelp-4-2/ -> nenhum arquivo em comum com os
# jobs y5 (que escrevem yelp5-*), entao roda em paralelo sem risco de conflito.
# yelp-2-ss NAO entra: o dataset yelp-comdrift-2-1-ss.csv nao existe.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
python experiments/26fill-exp-final.py
echo "exp26fill (yelp-4-2) done"
