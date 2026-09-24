#!/bin/bash -l
#SBATCH --job-name=drift-combo
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Roda UM combo, definido pela env var COMBO (passada via --export).
# Ex.: sbatch --job-name=d-yelp5-4-1 --export=ALL,COMBO=yelp5-4-1 job_combo.sh
# Escreve so em experiment26_yelp_kd5/<COMBO>/ -> zero conflito entre combos.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
echo "COMBO=$COMBO"
python experiments/26one-exp-final.py
echo "combo $COMBO done"
