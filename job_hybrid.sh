#!/bin/bash -l
#SBATCH --job-name=drift-hybrid
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# exp-27 (deteccao hibrida): UM stream por job, definido pela env var COMBO.
# Escreve so em experiment27_hybrid/<COMBO>/ -> N jobs em paralelo sem conflito.
# Resumivel: per_window existente e pulado, entao re-submeter continua de onde parou.
#
#   sbatch --job-name=h-airbnb-3-1 --export=ALL,COMBO=airbnb-3-1 job_hybrid.sh
#   sbatch --job-name=h-yelp-1-2 --export=ALL,COMBO=yelp-1-2,EXP27_SEEDS=0+1+2 job_hybrid.sh
#
# Atencao: --export do SLURM separa por virgula, entao listas vao com '+'
# (EXP27_SEEDS=0+1+2, EXP27_ARMS=hyb05+hyb10). O script aceita os dois.
#
# Ou use submit_hybrid.sh, que submete todos os combos de um preset.
source /opt/conda/etc/profile.d/conda.sh
conda activate meu-ambiente
cd ~/nlp-ensemble-framework/
echo "COMBO=$COMBO  ARMS=${EXP27_ARMS:-default}  SEEDS=${EXP27_SEEDS:-default}"
python experiments/27-hybrid-exp.py
echo "hybrid $COMBO done"
