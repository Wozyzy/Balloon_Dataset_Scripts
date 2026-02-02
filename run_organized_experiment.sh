#!/bin/bash
# ============================================================================
# Organized Multi-Parameter SR Experiment - Complete Pipeline
# ============================================================================
# Runs the full experiment pipeline with all outputs organized in experiment_outputs/
#
# Pipeline:
#   Phase 0: Downsample original images (2x, 4x, 8x, 16x)
#   Phase 1a: Bicubic upscaling (3 configs)
#   Phase 1b: PISA-SR upscaling (48 configs)
#   Phase 2: Prepare YOLO datasets (56 total)
#   Phase 3: Train YOLOv8 models (56 models)
#   Phase 4: Evaluate all models
#   Phase 5: Generate visualizations
#
# Usage:
#   bash scripts/run_organized_experiment.sh [OPTIONS]
#
# Options:
#   --output-dir PATH    Custom output directory (default: experiment_outputs)
#   --start-phase N      Start from phase N (0-5)
#   --dry-run            Show commands without executing
#   --quick-test         Use fewer epochs for testing (epochs=5, patience=3)
# ============================================================================

set -e  # Exit on error

# ============================================================================
# Configuration
# ============================================================================

# Base directory
BASE_DIR="/home/nekodu-01/Interns-Comfy-Trials/ikuru/balloon_dataset"
cd "$BASE_DIR"

# Default output directory
OUTPUT_DIR="$BASE_DIR/experiment_outputs"

# Conda environment
CONDA_ENV="ikuru-pisasr"

# Training parameters
EPOCHS=100
PATIENCE=20
BATCH=16
DEVICE=0

# ============================================================================
# Parse Arguments
# ============================================================================

DRY_RUN=false
START_PHASE=0
QUICK_TEST=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --start-phase)
            START_PHASE="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --quick-test)
            QUICK_TEST=true
            EPOCHS=5
            PATIENCE=3
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: bash scripts/run_organized_experiment.sh [--output-dir PATH] [--start-phase N] [--dry-run] [--quick-test]"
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

create_symlink() {
    local src="$1"
    local dst="$2"
    if [ -e "$src" ] && [ ! -e "$dst" ]; then
        ln -sf "$src" "$dst"
    fi
}

# ============================================================================
# Experiment Start
# ============================================================================

echo "========================================================================"
echo "Organized Multi-Parameter SR Experiment - Full Pipeline"
echo "========================================================================"
echo "Base directory:    $BASE_DIR"
echo "Output directory:  $OUTPUT_DIR"
echo "Conda env:         $CONDA_ENV"
echo "Training epochs:   $EPOCHS"
echo "Patience:          $PATIENCE"
echo "Start phase:       $START_PHASE"
echo "Dry run:           $DRY_RUN"
echo "Quick test:        $QUICK_TEST"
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
# Create Output Directory Structure
# ============================================================================

if [ $START_PHASE -eq 0 ]; then
    phase_header "Setup: Creating Organized Output Directory Structure"

    echo "Creating directory structure in: $OUTPUT_DIR"

    if [ "$DRY_RUN" = false ]; then
        mkdir -p "$OUTPUT_DIR"/{00_original,01_downsampled,02_bicubic_upscaled,03_sr_upscaled,04_yolo_datasets,05_trained_models,06_evaluation_results,07_visualizations}
        mkdir -p "$OUTPUT_DIR/04_yolo_datasets"/{baseline,bicubic,sr}
        mkdir -p "$OUTPUT_DIR/05_trained_models"/{baseline,bicubic,sr}

        # Copy original dataset as reference (symlinks to save space)
        if [ -d "$BASE_DIR/balloon/train" ]; then
            ln -sf "$BASE_DIR/balloon/train" "$OUTPUT_DIR/00_original/train"
            ln -sf "$BASE_DIR/balloon/val" "$OUTPUT_DIR/00_original/val"
        fi

        echo "✅ Directory structure created!"
    fi

    phase_complete "Setup"
fi

# ============================================================================
# Phase 0: Downsample Original Images (4 scales: 2x, 4x, 8x, 16x)
# ============================================================================

if [ $START_PHASE -le 0 ]; then
    phase_header "Phase 0: Downsample Original Images (4 scales)"
    echo "Downsampling balloon images at 2x, 4x, 8x, 16x"
    echo "Output: $OUTPUT_DIR/01_downsampled/"
    echo "Method: Bicubic interpolation"
    echo ""

    # Run downsampling with custom output directory
    run_cmd "python scripts/downsample_multiscale.py --scales 2 4 8 16 --output-dir $OUTPUT_DIR/01_downsampled"

    phase_complete "Phase 0: Downsampling"
fi

# ============================================================================
# Phase 1a: Bicubic Upscaling (3 configs)
# ============================================================================

if [ $START_PHASE -le 1 ]; then
    phase_header "Phase 1a: Bicubic Upscaling (3 configurations)"
    echo "Upscaling downsampled images using bicubic interpolation"
    echo "Output: $OUTPUT_DIR/02_bicubic_upscaled/"
    echo ""

    run_cmd "python scripts/upscale_bicubic_balloon.py --all --output-dir $OUTPUT_DIR/02_bicubic_upscaled"

    phase_complete "Phase 1a: Bicubic Upscaling"
fi

# ============================================================================
# Phase 1b: PISA-SR Upscaling (48 configs)
# ============================================================================

if [ $START_PHASE -le 1 ]; then
    phase_header "Phase 1b: PISA-SR Upscaling (48 configurations)"
    echo "Upscaling with PISA-SR: 16 (pix,sem) combinations × 3 scales"
    echo "Output: $OUTPUT_DIR/03_sr_upscaled/"
    echo "⏰ Estimated time: ~2-3 hours"
    echo ""

    run_cmd "python scripts/upscale_sr_balloon.py --all-scales --all-params --output-dir $OUTPUT_DIR/03_sr_upscaled"

    phase_complete "Phase 1b: PISA-SR Upscaling"
fi

# ============================================================================
# Phase 2: Prepare YOLO Datasets (56 total)
# ============================================================================

if [ $START_PHASE -le 2 ]; then
    phase_header "Phase 2: Prepare YOLO Datasets (56 total)"
    echo "Creating YOLO-format datasets:"
    echo "  - 5 Baseline (downsampled)"
    echo "  - 3 Bicubic"
    echo "  - 48 SR"
    echo "Output: $OUTPUT_DIR/04_yolo_datasets/"
    echo ""

    # Prepare baseline YOLO datasets
    echo "Preparing baseline YOLO datasets..."
    run_cmd "python scripts/prepare_lr_yolo.py --all --input-dir $OUTPUT_DIR/01_downsampled --output-dir $OUTPUT_DIR/04_yolo_datasets/baseline"

    # Prepare bicubic YOLO datasets
    echo "Preparing bicubic YOLO datasets..."
    run_cmd "python scripts/prepare_bicubic_yolo_balloon.py --all --input-dir $OUTPUT_DIR/02_bicubic_upscaled --output-dir $OUTPUT_DIR/04_yolo_datasets/bicubic"

    # Prepare SR YOLO datasets
    echo "Preparing SR YOLO datasets..."
    run_cmd "python scripts/prepare_sr_multiparam_yolo.py --all-scales --all-params --input-dir $OUTPUT_DIR/03_sr_upscaled --output-dir $OUTPUT_DIR/04_yolo_datasets/sr"

    phase_complete "Phase 2: YOLO Dataset Preparation"
fi

# ============================================================================
# Phase 3: Train YOLOv8 Models (56 models)
# ============================================================================

if [ $START_PHASE -le 3 ]; then
    phase_header "Phase 3: Train YOLOv8 Models (56 models)"
    echo "Training:"
    echo "  - 5 Baseline models"
    echo "  - 3 Bicubic models"
    echo "  - 48 SR models (16 combinations × 3 scales)"
    echo "Output: $OUTPUT_DIR/05_trained_models/"
    echo "⏰ Estimated time: ~63 hours sequential, ~16 hours with 4 GPUs"
    echo ""

    # Train baseline models
    echo "Training baseline models (5 models)..."
    run_cmd "python scripts/train_yolo_multiscale.py --all --epochs $EPOCHS --patience $PATIENCE --batch $BATCH --device $DEVICE --data-dir $OUTPUT_DIR/04_yolo_datasets/baseline --output-dir $OUTPUT_DIR/05_trained_models/baseline"

    # Train bicubic models
    echo "Training bicubic models (3 models)..."
    run_cmd "python scripts/train_bicubic_balloon.py --all --epochs $EPOCHS --patience $PATIENCE --batch $BATCH --device $DEVICE --data-dir $OUTPUT_DIR/04_yolo_datasets/bicubic --output-dir $OUTPUT_DIR/05_trained_models/bicubic"

    # Train SR models
    echo "Training SR models (48 models)..."
    echo "To parallelize across 4 GPUs, run these commands in separate terminals:"
    echo "  Terminal 1: python scripts/train_sr_multiparam.py --all-scales --group 1 --device 0 --epochs $EPOCHS --patience $PATIENCE --data-dir $OUTPUT_DIR/04_yolo_datasets/sr --output-dir $OUTPUT_DIR/05_trained_models/sr"
    echo "  Terminal 2: python scripts/train_sr_multiparam.py --all-scales --group 2 --device 1 --epochs $EPOCHS --patience $PATIENCE --data-dir $OUTPUT_DIR/04_yolo_datasets/sr --output-dir $OUTPUT_DIR/05_trained_models/sr"
    echo "  Terminal 3: python scripts/train_sr_multiparam.py --all-scales --group 3 --device 2 --epochs $EPOCHS --patience $PATIENCE --data-dir $OUTPUT_DIR/04_yolo_datasets/sr --output-dir $OUTPUT_DIR/05_trained_models/sr"
    echo "  Terminal 4: python scripts/train_sr_multiparam.py --all-scales --group 4 --device 3 --epochs $EPOCHS --patience $PATIENCE --data-dir $OUTPUT_DIR/04_yolo_datasets/sr --output-dir $OUTPUT_DIR/05_trained_models/sr"
    echo ""
    echo "Running sequentially on single GPU:"
    run_cmd "python scripts/train_sr_multiparam.py --all-scales --all-params --epochs $EPOCHS --patience $PATIENCE --batch $BATCH --device $DEVICE --data-dir $OUTPUT_DIR/04_yolo_datasets/sr --output-dir $OUTPUT_DIR/05_trained_models/sr"

    phase_complete "Phase 3: Model Training"
fi

# ============================================================================
# Phase 4: Evaluate All Models (56 models)
# ============================================================================

if [ $START_PHASE -le 4 ]; then
    phase_header "Phase 4: Evaluate All Models (56 models)"
    echo "Evaluating:"
    echo "  - 5 Baseline models"
    echo "  - 3 Bicubic models"
    echo "  - 48 SR models"
    echo "Output: $OUTPUT_DIR/06_evaluation_results/"
    echo ""

    run_cmd "python scripts/evaluate_models.py --multiparam-sr-comparison --models-dir $OUTPUT_DIR/05_trained_models --output-dir $OUTPUT_DIR/06_evaluation_results"

    phase_complete "Phase 4: Model Evaluation"
fi

# ============================================================================
# Phase 5: Generate Visualizations
# ============================================================================

if [ $START_PHASE -le 5 ]; then
    phase_header "Phase 5: Generate Visualizations"
    echo "Creating comprehensive visualizations:"
    echo "  1. Main comparison graph (56 models)"
    echo "  2. Parameter heatmaps (3 scales × 4x4 grids)"
    echo "  3. Best configurations (top 10 bar chart)"
    echo "  4. Parameter sensitivity plots"
    echo "Output: $OUTPUT_DIR/07_visualizations/"
    echo ""

    run_cmd "python scripts/plot_multiparam_sr_comparison.py --input $OUTPUT_DIR/06_evaluation_results/multiparam_sr_comparison_latest.csv --output-dir $OUTPUT_DIR/07_visualizations"

    phase_complete "Phase 5: Visualization Generation"
fi

# ============================================================================
# Experiment Complete
# ============================================================================

echo ""
echo "========================================================================"
echo "🎉 ORGANIZED EXPERIMENT COMPLETED!"
echo "========================================================================"
echo ""
echo "All outputs organized in: $OUTPUT_DIR"
echo ""
echo "📁 Directory Structure:"
echo "  00_original/            - Original balloon dataset (reference)"
echo "  01_downsampled/         - Downsampled images (2x, 4x, 8x, 16x)"
echo "  02_bicubic_upscaled/    - Bicubic upscaled images (3 configs)"
echo "  03_sr_upscaled/         - PISA-SR upscaled images (48 configs)"
echo "  04_yolo_datasets/       - YOLO-format datasets (56 total)"
echo "  05_trained_models/      - Trained YOLOv8 weights (56 models)"
echo "  06_evaluation_results/  - Evaluation CSVs and JSONs"
echo "  07_visualizations/      - Graphs and plots"
echo ""
echo "📊 Key Results:"
echo "  Evaluation CSV: $OUTPUT_DIR/06_evaluation_results/multiparam_sr_comparison_latest.csv"
echo "  Main Graph:     $OUTPUT_DIR/07_visualizations/multiparam_sr_comparison_56models.png"
echo ""
echo "💾 Total Storage: ~35 GB"
echo ""
echo "========================================================================"
