#!/bin/bash
# ============================================================================
# Multi-Parameter SR Experiment - Master Execution Script
# ============================================================================
# Complete pipeline for 48 SR parameter sweep experiments + 3 bicubic + 5 downsampled
#
# Phases:
#   1. Upscale with PISA-SR (48 SR datasets with different pix/sem combinations)
#   2. Prepare YOLO datasets (48 SR datasets)
#   3. Train SR models (48 models)
#   4. Evaluate Graph 1 (56 models: 5 downsampled + 3 bicubic + 48 SR)
#   5. Evaluate Graph 2 (51 models: same SR/bicubic, different seed downsampled)
#   6. Generate visualizations
#
# Usage:
#   bash scripts/run_multiparam_sr_experiment.sh [--dry-run] [--start-phase N]
#
# Options:
#   --dry-run        Show commands without executing
#   --start-phase N  Start from phase N (skip earlier phases)
#   --graph1-only    Only run phases 1-4 and 6 (skip Graph 2)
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

# Graph 2 seed (different from default 42)
GRAPH2_SEED=27228

# ============================================================================
# Parse Arguments
# ============================================================================

DRY_RUN=false
START_PHASE=1
GRAPH1_ONLY=false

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
        --graph1-only)
            GRAPH1_ONLY=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: bash scripts/run_multiparam_sr_experiment.sh [--dry-run] [--start-phase N] [--graph1-only]"
            exit 1
            ;;
    esac
done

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
echo "Multi-Parameter SR Experiment - Master Pipeline"
echo "========================================================================"
echo "Base directory:  $BASE_DIR"
echo "Conda env:       $CONDA_ENV"
echo "Training epochs: $EPOCHS"
echo "Patience:        $PATIENCE"
echo "Start phase:     $START_PHASE"
echo "Dry run:         $DRY_RUN"
echo "Graph 1 only:    $GRAPH1_ONLY"
echo "========================================================================"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "⚠️  DRY RUN MODE - Commands will be shown but not executed"
    echo ""
fi

# Activate conda environment
echo "Activating conda environment: $CONDA_ENV"
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

# ============================================================================
# Phase 1: PISA-SR Upscaling (48 datasets)
# ============================================================================

if [ $START_PHASE -le 1 ]; then
    phase_header "Phase 1/6: PISA-SR Upscaling (48 SR datasets)"
    echo "Upscaling with 16 (pix, sem) combinations across 3 scales"
    echo "This will create:"
    echo "  - 16 combinations × 3 scales = 48 SR image datasets"
    echo "  - ~10GB storage, ~2-3 hours runtime"
    echo ""

    run_cmd "python scripts/upscale_sr_balloon.py --all-scales --all-params"

    phase_complete "Phase 1: PISA-SR Upscaling"
fi

# ============================================================================
# Phase 2: Prepare YOLO Datasets (48 datasets)
# ============================================================================

if [ $START_PHASE -le 2 ]; then
    phase_header "Phase 2/6: Prepare YOLO Datasets (48 SR datasets)"
    echo "Creating YOLO-format datasets with symlinks and labels"
    echo ""

    run_cmd "python scripts/prepare_sr_multiparam_yolo.py --all-scales --all-params"

    phase_complete "Phase 2: YOLO Dataset Preparation"
fi

# ============================================================================
# Phase 3: Train SR Models (48 models)
# ============================================================================

if [ $START_PHASE -le 3 ]; then
    phase_header "Phase 3/6: Train SR Models (48 models)"
    echo "Training 48 YOLOv8 models (16 combinations × 3 scales)"
    echo "⏰ Estimated time: ~32 hours sequential, ~8 hours with 4 GPUs"
    echo ""
    echo "To parallelize across 4 GPUs, run these commands in separate terminals:"
    echo "  Terminal 1: python scripts/train_sr_multiparam.py --all-scales --group 1 --device 0 --epochs $EPOCHS --patience $PATIENCE"
    echo "  Terminal 2: python scripts/train_sr_multiparam.py --all-scales --group 2 --device 1 --epochs $EPOCHS --patience $PATIENCE"
    echo "  Terminal 3: python scripts/train_sr_multiparam.py --all-scales --group 3 --device 2 --epochs $EPOCHS --patience $PATIENCE"
    echo "  Terminal 4: python scripts/train_sr_multiparam.py --all-scales --group 4 --device 3 --epochs $EPOCHS --patience $PATIENCE"
    echo ""
    echo "Running sequentially on single GPU:"
    echo ""

    run_cmd "python scripts/train_sr_multiparam.py --all-scales --all-params --epochs $EPOCHS --patience $PATIENCE --batch $BATCH --device $DEVICE"

    phase_complete "Phase 3: Model Training"
fi

# ============================================================================
# Phase 4: Evaluate Graph 1 (56 models)
# ============================================================================

if [ $START_PHASE -le 4 ]; then
    phase_header "Phase 4/6: Evaluate Graph 1 (56 models)"
    echo "Evaluating:"
    echo "  - 5 downsampled models (default seed)"
    echo "  - 3 bicubic models"
    echo "  - 48 SR models (all pix/sem combinations)"
    echo "Total: 56 models"
    echo ""

    run_cmd "python scripts/evaluate_models.py --multiparam-sr-comparison"

    phase_complete "Phase 4: Graph 1 Evaluation"
fi

# ============================================================================
# Phase 5: Evaluate Graph 2 (51 models with different seed)
# ============================================================================

if [ $START_PHASE -le 5 ] && [ "$GRAPH1_ONLY" = false ]; then
    phase_header "Phase 5/6: Evaluate Graph 2 (51 models with seed $GRAPH2_SEED)"
    echo "Evaluating:"
    echo "  - 5 downsampled models (seed=$GRAPH2_SEED)"
    echo "  - 3 bicubic models (same as Graph 1)"
    echo "  - 48 SR models (same as Graph 1)"
    echo "Total: 51 models (tests SR generalization)"
    echo ""
    echo "⚠️  Note: Downsampled models with seed=$GRAPH2_SEED must be trained first:"
    echo "   python scripts/train_yolo_multiscale.py --all --seed $GRAPH2_SEED"
    echo ""

    run_cmd "python scripts/evaluate_models.py --multiparam-sr-comparison --seed $GRAPH2_SEED"

    phase_complete "Phase 5: Graph 2 Evaluation"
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

    # Graph 1 visualizations
    echo "Generating Graph 1 visualizations (default seed)..."
    run_cmd "python scripts/plot_multiparam_sr_comparison.py"

    # Graph 2 visualizations (if not graph1-only)
    if [ "$GRAPH1_ONLY" = false ]; then
        echo ""
        echo "Generating Graph 2 visualizations (seed $GRAPH2_SEED)..."
        run_cmd "python scripts/plot_multiparam_sr_comparison.py --input evaluation_results/multiparam_sr_comparison_seed${GRAPH2_SEED}_latest.csv --output-suffix seed${GRAPH2_SEED}"
    fi

    phase_complete "Phase 6: Visualization Generation"
fi

# ============================================================================
# Experiment Complete
# ============================================================================

echo ""
echo "========================================================================"
echo "🎉 EXPERIMENT COMPLETED!"
echo "========================================================================"
echo ""
echo "Results:"
echo "  📊 Evaluation CSVs:"
echo "     - evaluation_results/multiparam_sr_comparison_latest.csv (56 models)"
if [ "$GRAPH1_ONLY" = false ]; then
    echo "     - evaluation_results/multiparam_sr_comparison_seed${GRAPH2_SEED}_latest.csv (51 models)"
fi
echo ""
echo "  📈 Visualizations:"
echo "     - evaluation_results/multiparam_sr_comparison_56models.png"
echo "     - evaluation_results/sr_param_heatmaps.png"
echo "     - evaluation_results/sr_best_configs_top10.png"
echo "     - evaluation_results/sr_parameter_sensitivity.png"
if [ "$GRAPH1_ONLY" = false ]; then
    echo "     - evaluation_results/multiparam_sr_comparison_56models_seed${GRAPH2_SEED}.png"
    echo "     - evaluation_results/sr_param_heatmaps_seed${GRAPH2_SEED}.png"
    echo "     - evaluation_results/sr_best_configs_top10_seed${GRAPH2_SEED}.png"
    echo "     - evaluation_results/sr_parameter_sensitivity_seed${GRAPH2_SEED}.png"
fi
echo ""
echo "  🔬 Model Weights:"
echo "     - runs/detect/balloon_sr_*_pix*_sem*/ (48 SR models)"
echo ""
echo "========================================================================"
