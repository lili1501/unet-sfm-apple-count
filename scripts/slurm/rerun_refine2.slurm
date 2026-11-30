#!/bin/bash
# Pose refinement v2 (coarse-to-fine, with scale), continuing from the current refined poses.
#   sbatch scripts/slurm/rerun_refine2.slurm
#SBATCH --job-name=apple3d-refine2
#SBATCH --account=abe6165
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128gb
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_%j.log

module load conda
conda activate /blue/abe6165/shesadreep/envs/apple3d
cd "/blue/abe6165/shesadreep/Final Project/unet-sfm-apple-count"

cp work/world/views.json work/world/views_refined_v1.json

bash run_all.sh evalseg refine diagnose count failures ablate figures numbers \
    --force --set refine.start=current