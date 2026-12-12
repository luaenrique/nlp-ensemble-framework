#!/bin/bash -l
#SBATCH --job-name=drift-exp21
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Meu método (LoRA + MMD/JSD + convex hull), VARIANTE RE-WARMUP do detector:
# Rolling/Page-Hinkley re-aquecem a baseline após cada adaptação (vs. 20 = congelada).
# Saídas em experiment21_rewarmup_kw1_kd5/ (não colide com o exp-20).
# É RESUMÍVEL: cada run pula se o per_window CSV já existe → re-submeter continua.

source /opt/conda/etc/profile.d/conda.sh
conda activate /home/lua.enrique/.conda/envs/meu-ambiente

which python
python -c "import sys; print(sys.executable)"
python -c "import numpy; print(numpy.__file__)"

cd ~/nlp-ensemble-framework/
python experiments/21-exp-final.py
echo "exp21 done"
