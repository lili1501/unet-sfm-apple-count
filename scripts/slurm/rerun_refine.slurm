#!/bin/bash
# Re-run with photometric pose refinement (reuses work/: no download, training or COLMAP).
# Submit from the project root:
#   sbatch scripts/slurm/rerun_refine.slurm
#SBATCH --job-name=apple3d-refine
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128gb
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm_%j.log

module load conda
conda activate /blue/abe6165/shesadreep/envs/apple3d
cd "/blue/abe6165/shesadreep/Final Project/unet-sfm-apple-count"

python -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"

bash run_all.sh retune diagnose refine diagnose count baselines failures ablate figures numbers