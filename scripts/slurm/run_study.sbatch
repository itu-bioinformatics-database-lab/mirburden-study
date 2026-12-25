#!/bin/bash
# The whole study as one SLURM job on one node. The paper's runs used one 128-core node (122 worker processes):
# run 16 took 4.8 h and run 18 14.0 h. Edit the partition, account, e-mail and the two paths, then:  sbatch scripts/slurm/run_study.sbatch
#SBATCH --job-name=mirburden-study
#SBATCH -N 1
#SBATCH -n 128
#SBATCH --time=48:00:00
#SBATCH --output=mirburden-study-%j.out
##SBATCH --partition=YOUR_PARTITION
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --mail-type=BEGIN,END,FAIL
##SBATCH --mail-user=YOUR_EMAIL

REPO="$HOME/mirburden-study"          # this repository
PROJECT="$HOME/mirburden-project"     # data/, downloads/, config.json (docs/DATA.md)

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mirburden-study
export WORKERS=$(( ${SLURM_NTASKS:-128} > 8 ? ${SLURM_NTASKS:-128} - 6 : ${SLURM_NTASKS:-128} ))
bash "$REPO/scripts/run_study.sh" "$PROJECT"
