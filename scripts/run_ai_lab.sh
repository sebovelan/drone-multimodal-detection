#!/usr/bin/env bash
# ==============================================================================
# Aalborg University (AAU) AI-LAB — Slurm + Singularity GPU Job Script
# Unified Multimodal Drone Detection & Tracking (NTU-ARIS MMAUD ~50 GB Dataset)
#
# Single-sequence launch:
#   mkdir -p logs
#   sbatch scripts/run_ai_lab.sh
#
# Multi-sequence parallel launch (50 GB MMAUD dataset):
#   1. Uncomment the `#SBATCH --array=0-5` directive below.
#   2. Populate the `SEQUENCES` array with your extracted MMAUD sequence folders.
#   3. Run `sbatch scripts/run_ai_lab.sh`.
# ==============================================================================

#SBATCH --job-name=mmaud-drone-track
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --error=logs/slurm_%A_%a.err

# Uncomment for parallel multi-sequence batch evaluation across the 50 GB dataset:
##SBATCH --array=0-5

set -euo pipefail

# ------------------------------------------------------------------------------
# 1. Paths & Container Configuration (override via environment variables)
# ------------------------------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-$PWD}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/data/raw/MMAUD/V1/filesystem_format}"
WEIGHTS_PATH="${WEIGHTS_PATH:-$PROJECT_DIR/models/drone_yolov8n.pt}"
EXTRINSICS_JSON="${EXTRINSICS_JSON:-$PROJECT_DIR/configs/extrinsics_mavic3.json}"

# Standard AAU AI-LAB PyTorch Singularity container (adjust tag to match `ls /ceph/container/pytorch/`)
CONTAINER_IMG="${CONTAINER_IMG:-/ceph/container/pytorch/pytorch_24.09.sif}"

# Multi-sequence array (used automatically when SLURM_ARRAY_TASK_ID is set)
SEQUENCES=(
    "Mavic3"
    "Mavic2"
    "Phantom4"
    "Avata"
    "M300"
    "F450"
)

TASK_IDX="${SLURM_ARRAY_TASK_ID:-0}"
SEQ_NAME="${SEQUENCES[$TASK_IDX]:-Mavic3}"
SEQ_DIR="${SEQUENCE_DIR:-$DATA_ROOT/$SEQ_NAME}"
OUT_DIR="$PROJECT_DIR/results/ai_lab_${SEQ_NAME}"

mkdir -p "$PROJECT_DIR/logs" "$OUT_DIR"

echo "=============================================================================="
echo " AAU AI-LAB Multimodal Drone Tracking Job"
echo " Host          : $(hostname)"
echo " Slurm Job ID  : ${SLURM_JOB_ID:-local} (Array Task: ${TASK_IDX})"
echo " Sequence      : ${SEQ_NAME} -> ${SEQ_DIR}"
echo " Container     : ${CONTAINER_IMG}"
echo " Output Dir    : ${OUT_DIR}"
echo "=============================================================================="

# Optional extrinsics argument (only passed if calibrated JSON file exists)
EXTRINSICS_ARG=()
if [[ -f "$EXTRINSICS_JSON" ]]; then
    EXTRINSICS_ARG=(--extrinsics-json "$EXTRINSICS_JSON")
else
    echo "[WARN] Extrinsics file not found at '$EXTRINSICS_JSON'; running with uncalibrated identity extrinsics."
fi

# ------------------------------------------------------------------------------
# 2. Execute Inside Singularity Container with NVIDIA GPU Passthrough (--nv)
# ------------------------------------------------------------------------------
singularity exec --nv \
    --bind "$PROJECT_DIR:$PROJECT_DIR" \
    --bind "$DATA_ROOT:$DATA_ROOT" \
    "$CONTAINER_IMG" \
    bash -c "
        set -euo pipefail
        cd '$PROJECT_DIR'

        echo '[GPU CHECK] nvidia-smi:'
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

        # Install lightweight project deps into user site if not preinstalled in container
        python3 -m pip install --user --quiet -r requirements.txt

        # 1. Verify unit tests
        python3 -m unittest discover -s tests -v

        # 2. Run 4-way multimodal comparison + demo video on GPU
        python3 -m src.evaluate \
            --sequence-dir '$SEQ_DIR' \
            ${EXTRINSICS_ARG[*]:-} \
            --yolo-weights '$WEIGHTS_PATH' \
            --model compare \
            --device cuda \
            --via-transport \
            --save-demo-video '$OUT_DIR/${SEQ_NAME}_demo.mp4' \
            --demo-video-max-frames 300 \
            --output-dir '$OUT_DIR'

        # 3. Run M4 ablation & sensor-dropout benchmark on GPU
        python3 -m src.evaluation.ablation_runner \
            --sequence-dir '$SEQ_DIR' \
            --device cuda \
            --via-transport \
            --config configs/ablation_matrix.yaml \
            --output-dir '$OUT_DIR/ablation'
    "

echo "[DONE] Finished sequence '${SEQ_NAME}'. Artifacts saved to '${OUT_DIR}'."
