#!/usr/bin/env bash
# End-to-end run on a GPU workstation. Re-running is safe: finished stages are cached under work/.
#   bash run_all.sh                 # everything
#   bash run_all.sh from:count      # resume from a stage
#   bash run_all.sh from:prepare --set sfm.use_gpu=false

# activate the env only if it isn't already (the SLURM script normally does this)
if [[ "${CONDA_PREFIX:-}" != "/blue/abe6165/shesadreep/envs/apple3d" ]]; then
    module load conda
    eval "$(conda shell.bash hook)"
    conda activate /blue/abe6165/shesadreep/envs/apple3d
fi

set -euo pipefail
cd "$(dirname "$0")"
CFG=${CFG:-configs/default.yaml}
STAGES=${@:-all}
mkdir -p logs

# always build the small bundle, even if a stage fails, so the log can be shared
bundle() {
    tar czf results_bundle.tgz results/ work/manifest.json work/seg_data/stats.json \
        work/seg_models/*/history.csv work/seg_models/*/train_info.json work/seg_models/*/postprocess.json \
        work/colmap/sfm_summary.json work/colmap/side_split.json work/world/registration.json \
        logs/ 2>/dev/null || true
    echo "Upload results_bundle.tgz ($(du -h results_bundle.tgz 2>/dev/null | cut -f1))."
}
trap bundle EXIT

python -m apple3d.cli $STAGES --config "$CFG" 2>&1 | tee -a "logs/run_$(date +%Y%m%d_%H%M%S).log"