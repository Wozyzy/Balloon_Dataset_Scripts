#!/bin/bash
#
# Run Bicubic Upscaling Experiment - Master Execution Script
# ==========================================================
# Runs the entire Bicubic pipeline: upscaling -> YOLO prep -> training -> evaluation -> plotting
#
# Usage:
#     bash scripts/run_bicubic_experiment.sh
#     bash scripts/run_bicubic_experiment.sh --epochs 100 --patience 20
#

set -e  # Exit on error

# Parse arguments
EPOCHS=${EPOCHS:-100}
PATIENCE=${PATIENCE:-20}
DEVICE=${DEVICE:-0}
SEED=${SEED:-42}

while [[ $# -gt 0 ]]; do
    case $1 in
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --patience)
            PATIENCE="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Change to balloon_dataset directory
cd "$(dirname "$0")/.."
BASE_DIR=$(pwd)

echo -e "${BLUE}======================================================================"
echo "Bicubic Upscaling Experiment - Master Execution Script"
echo "======================================================================"
echo -e "Base directory: ${BASE_DIR}"
echo -e "Epochs:         ${EPOCHS}"
echo -e "Patience:       ${PATIENCE}"
echo -e "Device:         ${DEVICE}"
echo -e "Seed:           ${SEED}"
echo -e "======================================================================${NC}"
echo ""

# Phase 1: Bicubic Upscaling
echo -e "${YELLOW}======================================================================"
echo "PHASE 1: Bicubic Upscaling (4x)"
echo -e "======================================================================${NC}"
python scripts/upscale_bicubic_balloon.py --all

# Phase 2: Prepare YOLO Datasets
echo ""
echo -e "${YELLOW}======================================================================"
echo "PHASE 2: Prepare Bicubic YOLO Datasets"
echo -e "======================================================================${NC}"
python scripts/prepare_bicubic_yolo_balloon.py --all

# Phase 3: Create Data YAMLs
echo ""
echo -e "${YELLOW}======================================================================"
echo "PHASE 3: Create Bicubic Data YAML Configs"
echo -e "======================================================================${NC}"
python scripts/create_bicubic_data_yamls.py

# Phase 4: Train Bicubic Models
echo ""
echo -e "${YELLOW}======================================================================"
echo "PHASE 4: Train YOLOv8 on Bicubic Datasets"
echo -e "======================================================================${NC}"
python scripts/train_bicubic_balloon.py --all \
    --epochs ${EPOCHS} \
    --patience ${PATIENCE} \
    --device ${DEVICE} \
    --seed ${SEED}

# Phase 5: Evaluate Models
echo ""
echo -e "${YELLOW}======================================================================"
echo "PHASE 5: Evaluate Bicubic vs Downsampled Models"
echo -e "======================================================================${NC}"
python scripts/evaluate_models.py --bicubic-comparison --seed ${SEED}

# Phase 6: Generate Comparison Plots
echo ""
echo -e "${YELLOW}======================================================================"
echo "PHASE 6: Generate Bicubic Comparison Plots"
echo -e "======================================================================${NC}"
python scripts/plot_bicubic_comparison.py

# Summary
echo ""
echo -e "${GREEN}======================================================================"
echo "BICUBIC EXPERIMENT COMPLETED!"
echo "======================================================================"
echo ""
echo "Generated Outputs:"
echo "  - Bicubic upscaled images:"
echo "      ${BASE_DIR}/balloon_bicubic_16x_to_4x/"
echo "      ${BASE_DIR}/balloon_bicubic_8x_to_2x/"
echo "      ${BASE_DIR}/balloon_bicubic_4x_to_1x/"
echo ""
echo "  - YOLO datasets:"
echo "      ${BASE_DIR}/balloon_bicubic_16x_to_4x_yolo/"
echo "      ${BASE_DIR}/balloon_bicubic_8x_to_2x_yolo/"
echo "      ${BASE_DIR}/balloon_bicubic_4x_to_1x_yolo/"
echo ""
echo "  - Trained models:"
echo "      ${BASE_DIR}/runs/detect/balloon_bicubic_16x_to_4x/"
echo "      ${BASE_DIR}/runs/detect/balloon_bicubic_8x_to_2x/"
echo "      ${BASE_DIR}/runs/detect/balloon_bicubic_4x_to_1x/"
echo ""
echo "  - Evaluation results:"
echo "      ${BASE_DIR}/evaluation_results/bicubic_comparison_latest.csv"
echo "      ${BASE_DIR}/evaluation_results/bicubic_comparison_latest.json"
echo ""
echo "  - Comparison plots:"
echo "      ${BASE_DIR}/evaluation_results/bicubic_vs_downsampled_map50.png"
echo "      ${BASE_DIR}/evaluation_results/bicubic_all_metrics.png"
echo "      ${BASE_DIR}/evaluation_results/bicubic_improvement_bars.png"
echo "      ${BASE_DIR}/evaluation_results/bicubic_source_target_arrows.png"
echo -e "======================================================================${NC}"
