#!/bin/bash
#SBATCH --job-name=hw2p2_run2
#SBATCH --account=cis250019p
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/hw2p2_run2.out
#SBATCH --mail-user=jop204@pitt.edu
#SBATCH --mail-type=END,FAIL

mkdir -p logs
module load anaconda3
conda deactivate
conda activate /ocean/projects/cis250019p/mzhang23/TA/envs/IDLF26
export PYTHONNOUSERSITE=1

cd /jet/home/penuelap/
python CMU_Intro_Deep_Learning_HWs/HW2P2/train.py
