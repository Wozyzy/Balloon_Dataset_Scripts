#!/bin/bash
#
# PISA-SR Balloon Dataset Experiment - Master Execution Script
# =============================================================
# Runs the complete SR pipeline:
# 1. Upscale LR datasets with PISA-SR
# 2. Prepare YOLO datasets
# 3. Create data YAML configs
# 4. Train SR models
# 5. Evaluate all models
# 6. Generate comparison graphs
#
# Usage:
#   bash scripts/run_sr_experiment.sh
#   bash scripts/run_sr_experiment.sh --seed 42
#   bash scripts/run_sr_experiment.sh --skip-upscale  # Skip SR upscaling if already done
#

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
SEED=42
SKIP_UPSCALE=false
EPOCHS=100
PATIENCE=20
DEVICE=0

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --seed)
            SEED="$2"
            shift 2
            ;;
        --skip-upscale)
            SKIP_UPSCALE=true
            shift
            ;;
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
        -h|--help)
            echo "Usage: bash scripts/run_sr_experiment.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --seed N          Random seed for training (default: 42)"
            echo "  --skip-upscale    Skip PISA-SR upscaling (use if already done)"
            echo "  --epochs N        Training epochs (default: 100)"
            echo "  --patience N      Early stopping patience (default: 20)"
            echo "  --device N        GPU device (default: 0)"
            echo "  -h, --help        Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Change to balloon_dataset directory
cd "$(dirname "$0")/.."
BASE_DIR=$(pwd)

echo -e "${BLUE}======================================================================"
echo "PISA-SR Balloon Dataset Experiment"
echo "======================================================================${NC}"
echo -e "Base directory: ${YELLOW}$BASE_DIR${NC}"
echo -e "Seed:           ${YELLOW}$SEED${NC}"
echo -e "Epochs:         ${YELLOW}$EPOCHS${NC}"
echo -e "Patience:       ${YELLOW}$PATIENCE${NC}"
echo -e "Device:         ${YELLOW}$DEVICE${NC}"
echo -e "Skip upscale:   ${YELLOW}$SKIP_UPSCALE${NC}"
echo -e "${BLUE}======================================================================${NC}"
echo ""

# Timer
START_TIME=$(date +%s)

# ========== PHASE 1: PISA-SR Upscaling ==========
if [ "$SKIP_UPSCALE" = false ]; then
    echo -e "\n${GREEN}[Phase 1/6] PISA-SR Upscaling${NC}"
    echo "======================================================================"
    python scripts/upscale_sr_balloon.py --all
    echo -e "${GREEN}Phase 1 complete!${NC}\n"
else
    echo -e "\n${YELLOW}[Phase 1/6] Skipping PISA-SR Upscaling (--skip-upscale)${NC}\n"
fi

# ========== PHASE 2: Prepare YOLO Datasets ==========
echo -e "\n${GREEN}[Phase 2/6] Preparing SR YOLO Datasets${NC}"
echo "======================================================================"
python scripts/prepare_sr_yolo_balloon.py --all
echo -e "${GREEN}Phase 2 complete!${NC}\n"

# ========== PHASE 3: Create Data YAMLs ==========
echo -e "\n${GREEN}[Phase 3/6] Creating Data YAML Configs${NC}"
echo "======================================================================"
python scripts/create_sr_data_yamls.py
echo -e "${GREEN}Phase 3 complete!${NC}\n"

# ========== PHASE 4: Train SR Models ==========
echo -e "\n${GREEN}[Phase 4/6] Training SR Models${NC}"
echo "======================================================================"
python scripts/train_sr_balloon.py --all --seed $SEED --epochs $EPOCHS --patience $PATIENCE --device $DEVICE
echo -e "${GREEN}Phase 4 complete!${NC}\n"

# ========== PHASE 5: Evaluate Models ==========
echo -e "\n${GREEN}[Phase 5/6] Evaluating All Models${NC}"
echo "======================================================================"
if [ "$SEED" -eq 42 ]; then
    python scripts/evaluate_models.py --sr-comparison
else
    python scripts/evaluate_models.py --sr-comparison --seed $SEED
fi
echo -e "${GREEN}Phase 5 complete!${NC}\n"

# ========== PHASE 6: Generate Comparison Graphs ==========
echo -e "\n${GREEN}[Phase 6/6] Generating Comparison Graphs${NC}"
echo "======================================================================"
python scripts/plot_sr_comparison.py
echo -e "${GREEN}Phase 6 complete!${NC}\n"

# Timer
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo -e "\n${BLUE}======================================================================"
echo "EXPERIMENT COMPLETE!"
echo "======================================================================${NC}"
echo -e "Total time: ${YELLOW}${HOURS}h ${MINUTES}m ${SECONDS}s${NC}"
echo ""
echo "Results:"
echo "  - SR datasets: balloon_sr_{16x_to_4x,8x_to_2x,4x_to_1x}/"
echo "  - YOLO datasets: balloon_sr_*_yolo/"
echo "  - Trained models: runs/detect/balloon_sr_*/"
echo "  - Evaluation: evaluation_results/sr_comparison_latest.csv"
echo "  - Graphs: evaluation_results/sr_vs_downsampled_map50.png"
echo ""
echo -e "${GREEN}Check evaluation_results/ for comparison graphs!${NC}"
