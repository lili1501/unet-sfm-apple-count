#!/bin/bash
# Full pipeline on one B200. Submit from the project root:
#   sbatch scripts/slurm/run_all.slurm
#SBATCH --job-name=apple3d
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128gb
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm_%j.log

module load conda
conda activate /blue/abe6165/shesadreep/envs/apple3d
cd "/blue/abe6165/shesadreep/Final Project/unet-sfm-apple-count"

python -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"
colmap -h | head -2

bash run_all.sh ${STAGES:-from:prepare}
