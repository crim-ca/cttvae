#!/bin/bash
#SBATCH --job-name=VE                # Job name
#SBATCH --output=train_log_%j.txt       # Standard output file
#SBATCH --error=train_error_%j.txt      # Standard error file
#SBATCH --cpus-per-task=16              # Request 16 CPU cores
#SBATCH --mem=64G                       # Request 64 GB of memory
#SBATCH --gres=gpu:1                    # Request 1 GPU
#SBATCH --partition=ampere_80g          # Specify the correct partition
#SBATCH --time=3-00:00:00                 # Maximum run time (e.g., 24 hours)

# Load any necessary environment modules here if required by your setup
# module load cuda/11.x 
source /misc/binscratch/devicmi/tabdiff_env/
conda activate /misc/binscratch/devicmi/tabdiff_env

# Run your Python command
python main.py --dataname vehicle_insurance_claim --mode train --no_wandb --exp_name ve_exp3