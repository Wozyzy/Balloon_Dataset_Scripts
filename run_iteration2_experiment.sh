#!/bin/bash
# ============================================================================
# Complete SR Experiment - ITERATION 2
# ============================================================================
# Full experiment with ALL model types in iteration_2/:
#   - 48 SR models (PISA-SR with different pix/sem)
#   - 3 Bicubic models (16x→4x, 8x→2x, 4x→1x)
#   - 1 Baseline model (original resolution)
#   - 4 Downsampled models (2x, 4x, 8x, 16x)
#   Total: 56 models
#
# Usage:
#   bash scripts/run_iteration2_experiment.sh
#   bash scripts/run_iteration2_experiment.sh --seed 12345
#   bash scripts/run_iteration2_experiment.sh --start-phase 4
#
# ============================================================================

set -e

# ============================================================================
# Configuration
# ============================================================================

BASE_DIR="/home/nekodu-01/Interns-Comfy-Trials/ikuru/balloon_dataset"
ITERATION_NAME="iteration_2"
OUTPUT_DIR="${BASE_DIR}/${ITERATION_NAME}"

cd "$BASE_DIR"

CONDA_ENV="ikuru-pisasr"
EPOCHS=100
PATIENCE=20
BATCH=16
DEVICE=0

USE_RANDOM_SEED=true
CUSTOM_SEED=""
DRY_RUN=false
START_PHASE=1

# ============================================================================
# Parse Arguments
# ============================================================================

while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run) DRY_RUN=true; shift ;;
        --start-phase) START_PHASE="$2"; shift 2 ;;
        --seed) CUSTOM_SEED="$2"; USE_RANDOM_SEED=false; shift 2 ;;
        --random-seed) USE_RANDOM_SEED=true; shift ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --patience) PATIENCE="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --iteration) ITERATION_NAME="$2"; OUTPUT_DIR="${BASE_DIR}/${ITERATION_NAME}"; shift 2 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

# Generate seed
if [ "$USE_RANDOM_SEED" = true ] && [ -z "$CUSTOM_SEED" ]; then
    SEED=$(($(date +%s%N) % 100000))
else
    SEED="${CUSTOM_SEED:-42}"
fi

run_cmd() {
    echo ">>> $@"
    [ "$DRY_RUN" = false ] && eval "$@"
}

# ============================================================================
# Setup
# ============================================================================

echo "========================================================================"
echo "COMPLETE SR EXPERIMENT - ${ITERATION_NAME^^}"
echo "========================================================================"
echo "Output Dir: $OUTPUT_DIR"
echo "Seed:       $SEED"
echo "Epochs:     $EPOCHS"
echo "Models:     48 SR + 3 Bicubic + 1 Baseline + 4 Downsampled = 56 total"
echo "Start:      Phase $START_PHASE"
echo "========================================================================"

mkdir -p "$OUTPUT_DIR/runs/detect"
mkdir -p "$OUTPUT_DIR/evaluation_results"

cat > "$OUTPUT_DIR/config.txt" << EOF
ITERATION=${ITERATION_NAME}
SEED=${SEED}
EPOCHS=${EPOCHS}
PATIENCE=${PATIENCE}
DATE=$(date)
MODELS=56 (48 SR + 3 Bicubic + 1 Baseline + 4 Downsampled)
EOF

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

# ============================================================================
# Phase 1: PISA-SR Upscaling (48 datasets)
# ============================================================================

if [ $START_PHASE -le 1 ]; then
    echo ""
    echo "======== Phase 1/8: PISA-SR Upscaling (48 datasets) ========"
    echo "Output directory: $OUTPUT_DIR"
    
    run_cmd "python scripts/upscale_sr_balloon.py --all-scales --all-params --output-dir $OUTPUT_DIR --force"
    
    echo "✅ Phase 1 Complete"
fi

# ============================================================================
# Phase 2: Bicubic Upscaling (3 datasets)
# ============================================================================

if [ $START_PHASE -le 2 ]; then
    echo ""
    echo "======== Phase 2/8: Bicubic Upscaling (3 datasets) ========"
    echo "Output directory: $OUTPUT_DIR"
    
    run_cmd "python scripts/upscale_bicubic_balloon.py --all --output-dir $OUTPUT_DIR --force"
    
    echo "✅ Phase 2 Complete"
fi

# ============================================================================
# Phase 3: Prepare All YOLO Datasets
# ============================================================================

if [ $START_PHASE -le 3 ]; then
    echo ""
    echo "======== Phase 3/8: Prepare YOLO Datasets ========"
    
    # --- SR YOLO Datasets (48) ---
    echo "Creating 48 SR YOLO datasets..."
    for scale in "16x_to_4x" "8x_to_2x" "4x_to_1x"; do
        case $scale in
            "16x_to_4x") labels_src="$BASE_DIR/balloon_lr_16x_yolo/labels" ;;
            "8x_to_2x") labels_src="$BASE_DIR/balloon_lr_8x_yolo/labels" ;;
            "4x_to_1x") labels_src="$BASE_DIR/balloon_lr_yolo/labels" ;;
        esac

        for pix in 0.0 0.5 1.0 1.5; do
            for sem in 0.0 0.5 1.0 1.5; do
                sr_dir="$OUTPUT_DIR/balloon_sr_${scale}_pix${pix}_sem${sem}"
                yolo_dir="$OUTPUT_DIR/balloon_sr_${scale}_pix${pix}_sem${sem}_yolo"

                if [ -d "$sr_dir" ] && [ ! -d "$yolo_dir" ]; then
                    mkdir -p "$yolo_dir/images/train" "$yolo_dir/images/val"
                    mkdir -p "$yolo_dir/labels/train" "$yolo_dir/labels/val"
                    for split in train val; do
                        for img in "$sr_dir/$split"/*.png; do
                            [ -f "$img" ] && ln -sf "$img" "$yolo_dir/images/$split/"
                        done
                        [ -d "$labels_src/$split" ] && cp "$labels_src/$split"/*.txt "$yolo_dir/labels/$split/" 2>/dev/null || true
                    done
                fi
            done
        done
    done

    # --- Bicubic YOLO Datasets (3) ---
    echo "Creating 3 Bicubic YOLO datasets..."
    for scale in "16x_to_4x" "8x_to_2x" "4x_to_1x"; do
        case $scale in
            "16x_to_4x") labels_src="$BASE_DIR/balloon_lr_16x_yolo/labels" ;;
            "8x_to_2x") labels_src="$BASE_DIR/balloon_lr_8x_yolo/labels" ;;
            "4x_to_1x") labels_src="$BASE_DIR/balloon_lr_yolo/labels" ;;
        esac

        bicubic_dir="$OUTPUT_DIR/balloon_bicubic_${scale}"
        yolo_dir="$OUTPUT_DIR/balloon_bicubic_${scale}_yolo"

        if [ -d "$bicubic_dir" ] && [ ! -d "$yolo_dir" ]; then
            echo "  Creating: balloon_bicubic_${scale}_yolo"
            mkdir -p "$yolo_dir/images/train" "$yolo_dir/images/val"
            mkdir -p "$yolo_dir/labels/train" "$yolo_dir/labels/val"
            for split in train val; do
                for img in "$bicubic_dir/$split"/*.png; do
                    [ -f "$img" ] && ln -sf "$img" "$yolo_dir/images/$split/"
                done
                [ -d "$labels_src/$split" ] && cp "$labels_src/$split"/*.txt "$yolo_dir/labels/$split/" 2>/dev/null || true
            done
        fi
    done
    
    echo "✅ Phase 3 Complete"
fi

# ============================================================================
# Phase 4: Create YAML Configs
# ============================================================================

if [ $START_PHASE -le 4 ]; then
    echo ""
    echo "======== Phase 4/8: Create YAML Configs ========"
    
    # --- SR YAMLs (48) ---
    for scale in "16x_to_4x" "8x_to_2x" "4x_to_1x"; do
        for pix in 0.0 0.5 1.0 1.5; do
            for sem in 0.0 0.5 1.0 1.5; do
                cat > "$OUTPUT_DIR/data_sr_${scale}_pix${pix}_sem${sem}.yaml" << EOF
path: ${OUTPUT_DIR}/balloon_sr_${scale}_pix${pix}_sem${sem}_yolo
train: images/train
val: images/val
names:
  0: balloon
nc: 1
EOF
            done
        done
    done
    echo "  Created 48 SR YAML files"

    # --- Bicubic YAMLs (3) ---
    for scale in "16x_to_4x" "8x_to_2x" "4x_to_1x"; do
        cat > "$OUTPUT_DIR/data_bicubic_${scale}.yaml" << EOF
path: ${OUTPUT_DIR}/balloon_bicubic_${scale}_yolo
train: images/train
val: images/val
names:
  0: balloon
nc: 1
EOF
    done
    echo "  Created 3 Bicubic YAML files"

    # --- Baseline YAML (1) ---
    cat > "$OUTPUT_DIR/data_baseline.yaml" << EOF
path: ${BASE_DIR}/balloon
train: images/train
val: images/val
names:
  0: balloon
nc: 1
EOF
    echo "  Created 1 Baseline YAML file"

    # --- Downsampled YAMLs (4) ---
    for scale in 2 4 8 16; do
        if [ $scale -eq 4 ]; then
            yolo_path="${BASE_DIR}/balloon_lr_yolo"
        else
            yolo_path="${BASE_DIR}/balloon_lr_${scale}x_yolo"
        fi
        cat > "$OUTPUT_DIR/data_lr_${scale}x.yaml" << EOF
path: ${yolo_path}
train: images/train
val: images/val
names:
  0: balloon
nc: 1
EOF
    done
    echo "  Created 4 Downsampled YAML files"
    
    echo "✅ Phase 4 Complete (56 YAML files total)"
fi

# ============================================================================
# Phase 5: Train SR Models (48)
# ============================================================================

if [ $START_PHASE -le 5 ]; then
    echo ""
    echo "======== Phase 5/8: Train 48 SR Models (seed=$SEED) ========"
    
    for scale in "16x_to_4x" "8x_to_2x" "4x_to_1x"; do
        for pix in 0.0 0.5 1.0 1.5; do
            for sem in 0.0 0.5 1.0 1.5; do
                yaml="$OUTPUT_DIR/data_sr_${scale}_pix${pix}_sem${sem}.yaml"
                name="balloon_sr_${scale}_pix${pix}_sem${sem}_seed${SEED}"
                
                if [ -f "$yaml" ] && [ ! -d "$OUTPUT_DIR/runs/detect/$name" ]; then
                    echo "Training: $name"
                    run_cmd "yolo detect train data=$yaml model=yolov8n.pt epochs=$EPOCHS batch=$BATCH patience=$PATIENCE device=$DEVICE project=$OUTPUT_DIR/runs/detect name=$name seed=$SEED"
                fi
            done
        done
    done
    
    echo "✅ Phase 5 Complete"
fi

# ============================================================================
# Phase 6: Train Bicubic + Baseline + Downsampled Models (8)
# ============================================================================

if [ $START_PHASE -le 6 ]; then
    echo ""
    echo "======== Phase 6/8: Train Bicubic + Baseline + Downsampled (8 models) ========"
    
    # --- Bicubic Models (3) ---
    echo "Training 3 Bicubic models..."
    for scale in "16x_to_4x" "8x_to_2x" "4x_to_1x"; do
        yaml="$OUTPUT_DIR/data_bicubic_${scale}.yaml"
        name="balloon_bicubic_${scale}_seed${SEED}"
        
        if [ -f "$yaml" ] && [ ! -d "$OUTPUT_DIR/runs/detect/$name" ]; then
            echo "Training: $name"
            run_cmd "yolo detect train data=$yaml model=yolov8n.pt epochs=$EPOCHS batch=$BATCH patience=$PATIENCE device=$DEVICE project=$OUTPUT_DIR/runs/detect name=$name seed=$SEED"
        fi
    done

    # --- Baseline Model (1) ---
    echo "Training Baseline model..."
    yaml="$OUTPUT_DIR/data_baseline.yaml"
    name="balloon_baseline_seed${SEED}"
    
    if [ -f "$yaml" ] && [ ! -d "$OUTPUT_DIR/runs/detect/$name" ]; then
        echo "Training: $name"
        run_cmd "yolo detect train data=$yaml model=yolov8n.pt epochs=$EPOCHS batch=$BATCH patience=$PATIENCE device=$DEVICE project=$OUTPUT_DIR/runs/detect name=$name seed=$SEED"
    fi

    # --- Downsampled Models (4) ---
    echo "Training 4 Downsampled models..."
    for scale in 2 4 8 16; do
        yaml="$OUTPUT_DIR/data_lr_${scale}x.yaml"
        name="balloon_lr_${scale}x_seed${SEED}"
        
        if [ -f "$yaml" ] && [ ! -d "$OUTPUT_DIR/runs/detect/$name" ]; then
            echo "Training: $name"
            run_cmd "yolo detect train data=$yaml model=yolov8n.pt epochs=$EPOCHS batch=$BATCH patience=$PATIENCE device=$DEVICE project=$OUTPUT_DIR/runs/detect name=$name seed=$SEED"
        fi
    done
    
    echo "✅ Phase 6 Complete"
fi

# ============================================================================
# Phase 7: Evaluate All Models (56)
# ============================================================================

if [ $START_PHASE -le 7 ]; then
    echo ""
    echo "======== Phase 7/8: Evaluate All 56 Models ========"
    
    python << EOF
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

OUTPUT_DIR = Path('${OUTPUT_DIR}')
BASE_DIR = Path('${BASE_DIR}')
SEED = ${SEED}
results = []

print("Evaluating 48 SR models...")
for scale in ['16x_to_4x', '8x_to_2x', '4x_to_1x']:
    source = int(scale.split('x')[0])
    target = int(scale.split('_to_')[1].replace('x', ''))
    
    for pix in [0.0, 0.5, 1.0, 1.5]:
        for sem in [0.0, 0.5, 1.0, 1.5]:
            name = f'balloon_sr_{scale}_pix{pix}_sem{sem}_seed{SEED}'
            weights = OUTPUT_DIR / 'runs' / 'detect' / name / 'weights' / 'best.pt'
            yaml = OUTPUT_DIR / f'data_sr_{scale}_pix{pix}_sem{sem}.yaml'
            
            if weights.exists() and yaml.exists():
                try:
                    model = YOLO(str(weights))
                    m = model.val(data=str(yaml), verbose=False)
                    results.append({
                        'name': name, 'type': 'sr', 'scale': source, 'target_scale': target,
                        'lambda_pix': pix, 'lambda_sem': sem,
                        'mAP50': float(m.box.map50), 'mAP50-95': float(m.box.map),
                        'precision': float(m.box.mp), 'recall': float(m.box.mr)
                    })
                    print(f'  {name}: mAP50={m.box.map50:.4f}')
                except Exception as e:
                    print(f'  {name}: Error - {e}')

print("\nEvaluating 3 Bicubic models...")
for scale in ['16x_to_4x', '8x_to_2x', '4x_to_1x']:
    source = int(scale.split('x')[0])
    target = int(scale.split('_to_')[1].replace('x', ''))
    name = f'balloon_bicubic_{scale}_seed{SEED}'
    weights = OUTPUT_DIR / 'runs' / 'detect' / name / 'weights' / 'best.pt'
    yaml = OUTPUT_DIR / f'data_bicubic_{scale}.yaml'
    
    if weights.exists() and yaml.exists():
        try:
            model = YOLO(str(weights))
            m = model.val(data=str(yaml), verbose=False)
            results.append({
                'name': name, 'type': 'bicubic', 'scale': source, 'target_scale': target,
                'lambda_pix': None, 'lambda_sem': None,
                'mAP50': float(m.box.map50), 'mAP50-95': float(m.box.map),
                'precision': float(m.box.mp), 'recall': float(m.box.mr)
            })
            print(f'  {name}: mAP50={m.box.map50:.4f}')
        except Exception as e:
            print(f'  {name}: Error - {e}')

print("\nEvaluating Baseline model...")
name = f'balloon_baseline_seed{SEED}'
weights = OUTPUT_DIR / 'runs' / 'detect' / name / 'weights' / 'best.pt'
yaml = OUTPUT_DIR / 'data_baseline.yaml'

if weights.exists() and yaml.exists():
    try:
        model = YOLO(str(weights))
        m = model.val(data=str(yaml), verbose=False)
        results.append({
            'name': name, 'type': 'baseline', 'scale': 1, 'target_scale': 1,
            'lambda_pix': None, 'lambda_sem': None,
            'mAP50': float(m.box.map50), 'mAP50-95': float(m.box.map),
            'precision': float(m.box.mp), 'recall': float(m.box.mr)
        })
        print(f'  {name}: mAP50={m.box.map50:.4f}')
    except Exception as e:
        print(f'  {name}: Error - {e}')

print("\nEvaluating 4 Downsampled models...")
for scale in [2, 4, 8, 16]:
    name = f'balloon_lr_{scale}x_seed{SEED}'
    weights = OUTPUT_DIR / 'runs' / 'detect' / name / 'weights' / 'best.pt'
    yaml = OUTPUT_DIR / f'data_lr_{scale}x.yaml'
    
    if weights.exists() and yaml.exists():
        try:
            model = YOLO(str(weights))
            m = model.val(data=str(yaml), verbose=False)
            results.append({
                'name': name, 'type': 'downsampled', 'scale': scale, 'target_scale': scale,
                'lambda_pix': None, 'lambda_sem': None,
                'mAP50': float(m.box.map50), 'mAP50-95': float(m.box.map),
                'precision': float(m.box.mp), 'recall': float(m.box.mr)
            })
            print(f'  {name}: mAP50={m.box.map50:.4f}')
        except Exception as e:
            print(f'  {name}: Error - {e}')

if results:
    df = pd.DataFrame(results)
    csv = OUTPUT_DIR / 'evaluation_results' / f'all_results_seed{SEED}.csv'
    df.to_csv(csv, index=False)
    print(f'\nSaved: {csv} ({len(results)} models)')
    
    # Summary
    print("\n=== SUMMARY ===")
    for t in ['sr', 'bicubic', 'baseline', 'downsampled']:
        sub = df[df['type'] == t]
        if len(sub) > 0:
            print(f"{t:12}: {len(sub):2} models, mean mAP50={sub['mAP50'].mean():.4f}")
EOF
    
    echo "✅ Phase 7 Complete"
fi

# ============================================================================
# Phase 8: Generate Comprehensive Plots
# ============================================================================

if [ $START_PHASE -le 8 ]; then
    echo ""
    echo "======== Phase 8/8: Generate Plots ========"
    
    python << EOF
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path('${OUTPUT_DIR}')
SEED = ${SEED}

csv_files = list((OUTPUT_DIR / 'evaluation_results').glob('all_results_*.csv'))
if not csv_files:
    print('No CSV found!')
    exit()

df = pd.read_csv(csv_files[0])
print(f'Loaded {len(df)} results')

# Separate by type
sr_df = df[df['type'] == 'sr']
bicubic_df = df[df['type'] == 'bicubic']
baseline_df = df[df['type'] == 'baseline']
downsampled_df = df[df['type'] == 'downsampled']

# ========== Plot 1: Main Comparison (All types) ==========
fig, ax = plt.subplots(figsize=(14, 8))

# Downsampled (red X)
if len(downsampled_df) > 0:
    ds = downsampled_df.sort_values('target_scale')
    ax.plot(ds['target_scale'], ds['mAP50'], 'rx-', markersize=14, linewidth=2.5, 
            markeredgewidth=3, label='Downsampled', zorder=5)

# Baseline (black star)
if len(baseline_df) > 0:
    ax.scatter([1], baseline_df['mAP50'].values, s=300, c='black', marker='*', 
               label='Baseline (Original)', zorder=6)

# SR best per target scale (blue circles)
if len(sr_df) > 0:
    sr_best = sr_df.loc[sr_df.groupby('target_scale')['mAP50'].idxmax()]
    sr_best = sr_best.sort_values('target_scale')
    ax.plot(sr_best['target_scale'], sr_best['mAP50'], 'bo-', markersize=12, 
            linewidth=2.5, label='SR Best (PISA-SR)', zorder=4)

# Bicubic (green triangles)
if len(bicubic_df) > 0:
    bc = bicubic_df.sort_values('target_scale')
    ax.plot(bc['target_scale'], bc['mAP50'], 'g^-', markersize=12, linewidth=2.5, 
            label='Bicubic', zorder=4)

ax.set_xlabel('Target Resolution Scale', fontsize=14, fontweight='bold')
ax.set_ylabel('mAP@0.5', fontsize=14, fontweight='bold')
ax.set_title('Complete Comparison: Baseline vs Downsampled vs Bicubic vs SR', 
             fontsize=16, fontweight='bold')
ax.legend(loc='lower right', fontsize=12)
ax.grid(True, alpha=0.3)
ax.invert_xaxis()
ax.set_xticks([1, 2, 4, 8, 16])
ax.set_xticklabels(['1x', '2x', '4x', '8x', '16x'])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'evaluation_results' / 'main_comparison.png', dpi=300)
print('Saved: main_comparison.png')
plt.close()

# ========== Plot 2: SR Parameter Heatmaps ==========
if len(sr_df) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('SR Parameter Heatmaps (mAP@0.5)', fontsize=14, fontweight='bold')
    
    for idx, target in enumerate([4, 2, 1]):
        ax = axes[idx]
        sub = sr_df[sr_df['target_scale'] == target]
        heat = np.zeros((4, 4))
        pix_vals = [0.0, 0.5, 1.0, 1.5]
        sem_vals = [0.0, 0.5, 1.0, 1.5]
        
        for _, r in sub.iterrows():
            pi = pix_vals.index(r['lambda_pix'])
            si = sem_vals.index(r['lambda_sem'])
            heat[pi, si] = r['mAP50']
        
        im = ax.imshow(heat, cmap='RdYlGn', vmin=heat.min()*0.95, vmax=heat.max()*1.02)
        ax.set_xticks(range(4)); ax.set_xticklabels(sem_vals)
        ax.set_yticks(range(4)); ax.set_yticklabels(pix_vals)
        ax.set_xlabel('λ_sem'); ax.set_ylabel('λ_pix')
        scale_name = {4: '16x→4x', 2: '8x→2x', 1: '4x→1x'}[target]
        ax.set_title(f'{scale_name}')
        
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{heat[i,j]:.3f}', ha='center', va='center', fontsize=9)
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'evaluation_results' / 'sr_heatmaps.png', dpi=300)
    print('Saved: sr_heatmaps.png')
    plt.close()

# ========== Plot 3: Bar Comparison at Each Scale ==========
fig, ax = plt.subplots(figsize=(12, 7))

scales = [1, 2, 4]  # Bicubic targets
x = np.arange(len(scales))
width = 0.25

# Get values for each type at each scale
ds_vals = []
bc_vals = []
sr_vals = []

for s in scales:
    # Downsampled at this scale
    ds = downsampled_df[downsampled_df['target_scale'] == s]
    ds_vals.append(ds['mAP50'].values[0] if len(ds) > 0 else 0)
    
    # Bicubic at this scale
    bc = bicubic_df[bicubic_df['target_scale'] == s]
    bc_vals.append(bc['mAP50'].values[0] if len(bc) > 0 else 0)
    
    # SR best at this scale
    sr = sr_df[sr_df['target_scale'] == s]
    sr_vals.append(sr['mAP50'].max() if len(sr) > 0 else 0)

# Add baseline to scale 1
if len(baseline_df) > 0:
    ds_vals[0] = baseline_df['mAP50'].values[0]

bars1 = ax.bar(x - width, ds_vals, width, label='Downsampled/Baseline', color='#E74C3C')
bars2 = ax.bar(x, bc_vals, width, label='Bicubic', color='#27AE60')
bars3 = ax.bar(x + width, sr_vals, width, label='SR Best', color='#3498DB')

ax.set_xlabel('Target Resolution', fontsize=13)
ax.set_ylabel('mAP@0.5', fontsize=13)
ax.set_title('Comparison at Matching Target Resolutions', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(['1x (Original)', '2x', '4x'])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# Add value labels
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        if bar.get_height() > 0:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                   f'{bar.get_height():.3f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'evaluation_results' / 'bar_comparison.png', dpi=300)
print('Saved: bar_comparison.png')
plt.close()

# ========== Plot 4: Top 10 Overall ==========
fig, ax = plt.subplots(figsize=(12, 6))
top10 = df.nlargest(10, 'mAP50')

colors = {'sr': '#3498DB', 'bicubic': '#27AE60', 'baseline': 'black', 'downsampled': '#E74C3C'}
bar_colors = [colors.get(t, 'gray') for t in top10['type']]

bars = ax.barh(range(len(top10)), top10['mAP50'], color=bar_colors)
ax.set_yticks(range(len(top10)))
ax.set_yticklabels(top10['name'])
ax.set_xlabel('mAP@0.5')
ax.set_title('Top 10 Models Overall', fontsize=14, fontweight='bold')
ax.invert_yaxis()

for bar in bars:
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2, 
           f'{bar.get_width():.4f}', va='center', fontsize=9)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=colors['baseline'], label='Baseline'),
    Patch(facecolor=colors['downsampled'], label='Downsampled'),
    Patch(facecolor=colors['bicubic'], label='Bicubic'),
    Patch(facecolor=colors['sr'], label='SR (PISA-SR)')
]
ax.legend(handles=legend_elements, loc='lower right')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'evaluation_results' / 'top10_overall.png', dpi=300)
print('Saved: top10_overall.png')
plt.close()

print('\nAll plots generated!')
EOF
    
    echo "✅ Phase 8 Complete"
fi

# ============================================================================
# Done
# ============================================================================

echo ""
echo "========================================================================"
echo "🎉 COMPLETE EXPERIMENT FINISHED! (Seed: $SEED)"
echo "========================================================================"
echo ""
echo "📁 All outputs in: $OUTPUT_DIR"
echo ""
echo "Models trained: 56 total"
echo "  - 48 SR models (PISA-SR)"
echo "  - 3 Bicubic models"
echo "  - 1 Baseline model"
echo "  - 4 Downsampled models"
echo ""
echo "Key outputs:"
echo "  - $OUTPUT_DIR/evaluation_results/all_results_seed${SEED}.csv"
echo "  - $OUTPUT_DIR/evaluation_results/main_comparison.png"
echo "  - $OUTPUT_DIR/evaluation_results/sr_heatmaps.png"
echo "  - $OUTPUT_DIR/evaluation_results/bar_comparison.png"
echo "  - $OUTPUT_DIR/evaluation_results/top10_overall.png"
echo ""
echo "========================================================================"
