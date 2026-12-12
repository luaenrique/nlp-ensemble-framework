#!/bin/bash -l

#SBATCH --job-name=meu-treino

#SBATCH --gres=gpu:1

#SBATCH --mem=32G

#SBATCH --cpus-per-task=8

#SBATCH --output=%x_%j.out

#SBATCH --error=%x_%j.err

source /opt/conda/etc/profile.d/conda.sh

conda activate meu-ambiente



python experiments/20-exp-final.py

