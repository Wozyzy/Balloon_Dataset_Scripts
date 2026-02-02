#!/bin/bash
# ============================================================================
# Multi-Parameter SR Experiment - New Seed Version
# ============================================================================
# Same as run_multiparam_sr_experiment.sh but uses a RANDOM SEED for training.
#
# Key difference:
#   - Training uses --random-seed flag OR specified --seed value
#   - Model names will include the seed suffix: balloon_sr_*_seed<SEED>
#
# Usage:
#   bash scripts/run_multiparam_sr_experiment_newseed.sh
#   bash scripts/run_multiparam_sr_experiment_newseed.sh --seed 12345
#   bash scripts/run_multiparam_sr_experiment_newseed.sh --random-seed
#   bash scripts/run_multiparam_sr_experiment_newseed.sh --start-phase 3
#
# ============================================================================

set -e  # Exit on error

# ============================================================================
# Configuration
# ============================================================================

# Base directory
BASE_DIR="/home/nekodu-01/Interns-Comfy-Trials/ikuru/balloon_dataset"
cd "$BASE_DIR"

# Conda environment
CONDA_ENV="ikuru-pisasr"

# Training parameters
EPOCHS=100
PATIENCE=20
BATCH=16
DEVICE=0

# Seed configuration - will be set via arguments
USE_RANDOM_SEED=true
CUSTOM_SEED=""

# ============================================================================
# Parse Arguments
# ============================================================================

DRY_RUN=false
START_PHASE=1
SKIP_SR_UPSCALE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --start-phase)
            START_PHASE="$2"
            shift 2
            ;;
        --seed)
            CUSTOM_SEED="$2"
            USE_RANDOM_SEED=false
            shift 2
            ;;
        --random-seed)
            USE_RANDOM_SEED=true
            shift
            ;;
        --skip-sr-upscale)
            SKIP_SR_UPSCALE=true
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
        *)
            echo "Unknown option: $1"
            echo "Usage: bash scripts/run_multiparam_sr_experiment_newseed.sh [options]"
            echo ""
            echo "Options:"
            echo "  --seed <N>         Use specific seed (e.g., --seed 12345)"
            echo "  --random-seed      Use random seed (default)"
            echo "  --start-phase <N>  Start from phase N (1-6)"
            echo "  --skip-sr-upscale  Skip SR upscaling (use existing SR images)"
            echo "  --epochs <N>       Training epochs (default: 100)"
            echo "  --patience <N>     Early stopping patience (default: 20)"
            echo "  --device <N>       GPU device (default: 0)"
            echo "  --dry-run          Show commands without executing"
            exit 1
            ;;
    esac
done

# Generate random seed if needed
if [ "$USE_RANDOM_SEED" = true ] && [ -z "$CUSTOM_SEED" ]; then
    # Generate seed from current time
    SEED=$(($(date +%s%N) % 100000))
else
    SEED="${CUSTOM_SEED:-42}"
fi

# ============================================================================
# Helper Functions
# ============================================================================

run_cmd() {
    echo ""
    echo ">>> $@"
    if [ "$DRY_RUN" = false ]; then
        eval "$@"
    fi
}

phase_header() {
    echo ""
    echo "========================================================================"
    echo "$1"
    echo "========================================================================"
}

phase_complete() {
    echo ""
    echo "✅ $1 completed!"
    echo ""
}

# ============================================================================
# Experiment Start
# ============================================================================

echo "========================================================================"
echo "Multi-Parameter SR Experiment - NEW SEED VERSION"
echo "========================================================================"
echo "Base directory:  $BASE_DIR"
echo "Conda env:       $CONDA_ENV"
echo "Training epochs: $EPOCHS"
echo "Patience:        $PATIENCE"
echo "Device:          $DEVICE"
echo ""
echo "🎲 SEED:          $SEED"
echo ""
echo "Start phase:     $START_PHASE"
echo "Dry run:         $DRY_RUN"
echo "Skip SR upscale: $SKIP_SR_UPSCALE"
echo "========================================================================"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "⚠️  DRY RUN MODE - Commands will be shown but not executed"
    echo ""
fi

# Save seed to a file for reference
echo "$SEED" > "$BASE_DIR/current_experiment_seed.txt"
echo "Seed saved to: $BASE_DIR/current_experiment_seed.txt"

# Activate conda environment
echo "Activating conda environment: $CONDA_ENV"
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

# ============================================================================
# Phase 1: PISA-SR Upscaling (48 datasets) - OPTIONAL
# ============================================================================

if [ $START_PHASE -le 1 ] && [ "$SKIP_SR_UPSCALE" = false ]; then
    phase_header "Phase 1/6: PISA-SR Upscaling (48 SR datasets)"
    echo "Upscaling with 16 (pix, sem) combinations across 3 scales"
    echo "This will create:"
    echo "  - 16 combinations × 3 scales = 48 SR image datasets"
    echo "  - ~10GB storage, ~2-3 hours runtime"
    echo ""
    echo "⚠️  Note: SR upscaling is SEED-INDEPENDENT (same images for all seeds)"
    echo ""

    run_cmd "python scripts/upscale_sr_balloon.py --all-scales --all-params"

    phase_complete "Phase 1: PISA-SR Upscaling"
elif [ "$SKIP_SR_UPSCALE" = true ]; then
    echo ""
    echo "Skipping Phase 1: SR upscaling (--skip-sr-upscale flag set)"
    echo ""
fi

# ============================================================================
# Phase 2: Prepare YOLO Datasets (48 datasets) - OPTIONAL
# ============================================================================

if [ $START_PHASE -le 2 ] && [ "$SKIP_SR_UPSCALE" = false ]; then
    phase_header "Phase 2/6: Prepare YOLO Datasets (48 SR datasets)"
    echo "Creating YOLO-format datasets with symlinks and labels"
    echo ""

    run_cmd "python scripts/prepare_sr_multiparam_yolo.py --all-scales --all-params"

    phase_complete "Phase 2: YOLO Dataset Preparation"
fi

# ============================================================================
# Phase 3: Train SR Models (48 models) - WITH NEW SEED
# ============================================================================

if [ $START_PHASE -le 3 ]; then
    phase_header "Phase 3/6: Train SR Models (48 models) - SEED: $SEED"
    echo "Training 48 YOLOv8 models (16 combinations × 3 scales)"
    echo "🎲 Using SEED: $SEED"
    echo "⏰ Estimated time: ~32 hours sequential"
    echo ""

    run_cmd "python scripts/train_sr_multiparam.py --all-scales --all-params --epochs $EPOCHS --patience $PATIENCE --batch $BATCH --device $DEVICE --seed $SEED"

    phase_complete "Phase 3: Model Training with seed=$SEED"
fi

# ============================================================================
# Phase 4: Evaluate Models (56 models)
# ============================================================================

if [ $START_PHASE -le 4 ]; then
    phase_header "Phase 4/6: Evaluate Models (56 models) - SEED: $SEED"
    echo "Evaluating:"
    echo "  - 5 downsampled models (default seed or seed=$SEED if available)"
    echo "  - 3 bicubic models"
    echo "  - 48 SR models (trained with seed=$SEED)"
    echo "Total: 56 models"
    echo ""

    # Always pass seed to find seed-specific SR models
    # The script will use default downsampled models if seed-specific ones don't exist
    run_cmd "python scripts/evaluate_models.py --multiparam-sr-comparison --seed $SEED"

    phase_complete "Phase 4: Evaluation"
fi

# ============================================================================
# Phase 5: Additional Evaluation (Optional - skip for new seed)
# ============================================================================

if [ $START_PHASE -le 5 ]; then
    phase_header "Phase 5/6: Additional Cross-Seed Evaluation"
    echo "⏭️  Skipping Phase 5 in new seed version"
    echo "   (Cross-seed evaluation is done in original script)"
    echo ""
fi

# ============================================================================
# Phase 6: Generate Visualizations
# ============================================================================

if [ $START_PHASE -le 6 ]; then
    phase_header "Phase 6/6: Generate Comprehensive Visualizations"
    echo "Creating:"
    echo "  1. Main comparison graph (56 models)"
    echo "  2. Parameter heatmaps (3 scales × 4x4 grids)"
    echo "  3. Best configurations (top 10 bar chart)"
    echo "  4. Parameter sensitivity plots"
    echo ""

    # Find the latest CSV for this experiment
    LATEST_CSV=$(ls -t evaluation_results/multiparam_sr_comparison_*.csv 2>/dev/null | head -1)
    
    if [ -n "$LATEST_CSV" ]; then
        echo "Using evaluation results: $LATEST_CSV"
        run_cmd "python scripts/plot_multiparam_sr_comparison.py --input $LATEST_CSV --output-suffix seed${SEED}"
    else
        echo "⚠️  No evaluation CSV found. Running default plot generation..."
        run_cmd "python scripts/plot_multiparam_sr_comparison.py --output-suffix seed${SEED}"
    fi

    phase_complete "Phase 6: Visualization Generation"
fi

# ============================================================================
# Experiment Complete
# ============================================================================

echo ""
echo "========================================================================"
echo "🎉 EXPERIMENT COMPLETED! (SEED: $SEED)"
echo "========================================================================"
echo ""
echo "🎲 Seed used: $SEED"
echo "   Saved to: $BASE_DIR/current_experiment_seed.txt"
echo ""
echo "Results:"
echo "  📊 Evaluation CSV:"
echo "     - evaluation_results/multiparam_sr_comparison_latest.csv"
echo ""
echo "  📈 Visualizations (with seed${SEED} suffix):"
echo "     - evaluation_results/multiparam_sr_comparison_56models_seed${SEED}.png"
echo "     - evaluation_results/sr_param_heatmaps_seed${SEED}.png"
echo "     - evaluation_results/sr_best_configs_top10_seed${SEED}.png"
echo "     - evaluation_results/sr_parameter_sensitivity_seed${SEED}.png"
echo ""
echo "  🔬 Model Weights:"
echo "     - runs/detect/balloon_sr_*_pix*_sem*_seed${SEED}/ (48 SR models)"
echo ""
echo "========================================================================"
