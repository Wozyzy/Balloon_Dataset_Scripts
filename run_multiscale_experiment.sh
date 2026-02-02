#!/bin/bash
# Master script to run complete multi-resolution experiment
# Runs the entire pipeline from downsampling to final visualization

set -e  # Exit on error

echo "========================================"
echo "Multi-Resolution Balloon Dataset Experiment"
echo "========================================"
echo ""

# Change to balloon_dataset directory
cd "$(dirname "$0")/.."
echo "Working directory: $(pwd)"
echo ""

# Phase 1: Dataset Preparation
echo "========================================"
echo "Phase 1: Dataset Preparation"
echo "========================================"
echo ""

echo "Step 1.1: Creating Downsampled Datasets"
echo "----------------------------------------"
python scripts/downsample_multiscale.py --scales 2 8 16
echo ""

echo "Step 1.2: Preparing YOLO Datasets"
echo "----------------------------------------"
python scripts/prepare_lr_yolo.py --all
echo ""

echo "Step 1.3: Creating Data YAML Configs"
echo "----------------------------------------"
python scripts/create_data_yamls.py
echo ""

# Phase 2: Model Training
echo "========================================"
echo "Phase 2: Model Training"
echo "========================================"
echo ""
echo "⚠️  This will take approximately 2 hours"
echo ""

python scripts/train_yolo_multiscale.py --all --epochs 100 --patience 20 --device 0
echo ""

# Phase 3: Evaluation
echo "========================================"
echo "Phase 3: Evaluation and Visualization"
echo "========================================"
echo ""

echo "Step 3.1: Evaluating All Models"
echo "----------------------------------------"
python scripts/evaluate_models.py --multiscale
echo ""

echo "Step 3.2: Generating Comparison Graphs"
echo "----------------------------------------"
python scripts/plot_resolution_comparison.py
echo ""

# Summary
echo "========================================"
echo "🎉 Experiment Complete!"
echo "========================================"
echo ""
echo "Results:"
echo "  - CSV:    evaluation_results/multiscale_comparison_latest.csv"
echo "  - JSON:   evaluation_results/multiscale_comparison_latest.json"
echo "  - Graphs: evaluation_results/resolution_vs_map50.png"
echo ""
echo "Datasets created:"
echo "  - balloon_lr_2x/      (1/2 scale)"
echo "  - balloon_lr_8x/      (1/8 scale)"
echo "  - balloon_lr_16x/     (1/16 scale)"
echo ""
echo "Models trained:"
echo "  - runs/detect/balloon_lr_2x/"
echo "  - runs/detect/balloon_lr_4x/"
echo "  - runs/detect/balloon_lr_8x/"
echo "  - runs/detect/balloon_lr_16x/"
echo ""
