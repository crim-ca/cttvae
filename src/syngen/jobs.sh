#!/bin/bash
 
#SBATCH --job-name=datagen
#SBATCH --mail-user=milosh.devic@crim.ca
#SBATCH --ntasks=1
#SBATCH --mem=100G
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:2
#SBATCH --partition=ampere_48g
#SBATCH --output=log/py_%x.out.%j.txt
 
source /misc/home/RD/devicmi/.bashrc
conda init
conda activate syngen
cd /misc/home/RD/devicmi/syngen/syngen/syngen01
python -m src.syngen.main > results.out
