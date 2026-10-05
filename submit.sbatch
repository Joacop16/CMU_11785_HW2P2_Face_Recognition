#!/bin/bash
#SBATCH --job-name=hw2p2
#SBATCH --account=cis250019p
#SBATCH --array=1-3
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/hw2p2_%A_%a.out
#SBATCH --mail-user=jop204@pitt.edu
#SBATCH --mail-type=END,FAIL

mkdir -p logs
module load anaconda3
conda deactivate
conda activate /ocean/projects/cis250019p/mzhang23/TA/envs/IDLF26
export PYTHONNOUSERSITE=1

cd /jet/home/penuelap/
python CMU_Intro_Deep_Learning_HWs/HW2P2/train.py
