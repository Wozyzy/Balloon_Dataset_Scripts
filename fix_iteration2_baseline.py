#!/usr/bin/env python3
"""
Fix iteration_2 results by adding baseline evaluation and regenerating plots
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Paths
BASE_DIR = Path("/home/nekodu-01/Interns-Comfy-Trials/ikuru/balloon_dataset")
ITERATION_DIR = BASE_DIR / "iteration_2"
BASELINE_WEIGHTS = BASE_DIR / "runs/detect/balloon_baseline/weights/best.pt"
BASELINE_YAML = BASE_DIR / "data.yaml"  # Use the original baseline YAML
CSV_PATH = ITERATION_DIR / "evaluation_results/all_results_seed13141.csv"
OUTPUT_DIR = ITERATION_DIR / "evaluation_results"

print("=" * 70)
print("FIXING ITERATION_2: Adding Baseline + Regenerating Plots")
print("=" * 70)

# Step 1: Load existing results
print(f"\n1. Loading existing results from: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"   Current models: {len(df)}")
print(f"   Types: {df['type'].value_counts().to_dict()}")

# Step 2: Evaluate baseline if not present
baseline_exists = (df['type'] == 'baseline').any()
if not baseline_exists:
    print(f"\n2. Baseline missing! Evaluating baseline model...")
    print(f"   Weights: {BASELINE_WEIGHTS}")
    print(f"   YAML: {BASELINE_YAML}")

    if BASELINE_WEIGHTS.exists() and BASELINE_YAML.exists():
        try:
            model = YOLO(str(BASELINE_WEIGHTS))
            metrics = model.val(data=str(BASELINE_YAML), verbose=False)

            baseline_result = {
                'name': 'balloon_baseline',
                'type': 'baseline',
                'scale': 1,
                'target_scale': 1,
                'lambda_pix': None,
                'lambda_sem': None,
                'mAP50': float(metrics.box.map50),
                'mAP50-95': float(metrics.box.map),
                'precision': float(metrics.box.mp),
                'recall': float(metrics.box.mr)
            }

            # Add baseline to dataframe
            df = pd.concat([df, pd.DataFrame([baseline_result])], ignore_index=True)
            print(f"   ✓ Baseline evaluated: mAP50={baseline_result['mAP50']:.4f}")

            # Save updated CSV
            df.to_csv(CSV_PATH, index=False)
            print(f"   ✓ Updated CSV saved: {len(df)} models total")
        except Exception as e:
            print(f"   ✗ Error evaluating baseline: {e}")
    else:
        print(f"   ✗ Baseline files not found!")
        if not BASELINE_WEIGHTS.exists():
            print(f"      Missing: {BASELINE_WEIGHTS}")
        if not BASELINE_YAML.exists():
            print(f"      Missing: {BASELINE_YAML}")
else:
    print(f"\n2. Baseline already exists in CSV - skipping evaluation")

# Step 3: Separate by type
print(f"\n3. Preparing data for plotting...")
sr_df = df[df['type'] == 'sr']
bicubic_df = df[df['type'] == 'bicubic']
baseline_df = df[df['type'] == 'baseline']
downsampled_df = df[df['type'] == 'downsampled']

print(f"   SR models: {len(sr_df)}")
print(f"   Bicubic models: {len(bicubic_df)}")
print(f"   Baseline models: {len(baseline_df)}")
print(f"   Downsampled models: {len(downsampled_df)}")

# ========== Plot 1: Main Comparison ==========
print(f"\n4. Generating main_comparison.png...")
fig, ax = plt.subplots(figsize=(14, 8))

# Downsampled (red X)
if len(downsampled_df) > 0:
    ds = downsampled_df.sort_values('target_scale')
    ax.plot(ds['target_scale'], ds['mAP50'], 'rx-', markersize=14, linewidth=2.5,
            markeredgewidth=3, label='Downsampled', zorder=5)

# Baseline (black star) - FIXED!
if len(baseline_df) > 0:
    ax.scatter([1], baseline_df['mAP50'].values, s=400, c='black', marker='*',
               label='Baseline (Original)', zorder=6, edgecolors='gold', linewidths=2)
    print(f"   ✓ Baseline added to plot: mAP50={baseline_df['mAP50'].values[0]:.4f}")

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
plt.savefig(OUTPUT_DIR / 'main_comparison.png', dpi=300)
print(f"   ✓ Saved: main_comparison.png")
plt.close()

# ========== Plot 2: SR Parameter Heatmaps ==========
print(f"\n5. Generating sr_heatmaps.png...")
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
    plt.savefig(OUTPUT_DIR / 'sr_heatmaps.png', dpi=300)
    print(f"   ✓ Saved: sr_heatmaps.png")
    plt.close()

# ========== Plot 3: Bar Comparison ==========
print(f"\n6. Generating bar_comparison.png...")
fig, ax = plt.subplots(figsize=(12, 7))

scales = [1, 2, 4]
x = np.arange(len(scales))
width = 0.25

ds_vals = []
bc_vals = []
sr_vals = []

for s in scales:
    # Downsampled at this scale (or baseline at 1x)
    if s == 1 and len(baseline_df) > 0:
        ds_vals.append(baseline_df['mAP50'].values[0])
    else:
        ds = downsampled_df[downsampled_df['target_scale'] == s]
        ds_vals.append(ds['mAP50'].values[0] if len(ds) > 0 else 0)

    # Bicubic at this scale
    bc = bicubic_df[bicubic_df['target_scale'] == s]
    bc_vals.append(bc['mAP50'].values[0] if len(bc) > 0 else 0)

    # SR best at this scale
    sr = sr_df[sr_df['target_scale'] == s]
    sr_vals.append(sr['mAP50'].max() if len(sr) > 0 else 0)

bars1 = ax.bar(x - width, ds_vals, width, label='Baseline/Downsampled', color='#E74C3C')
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
plt.savefig(OUTPUT_DIR / 'bar_comparison.png', dpi=300)
print(f"   ✓ Saved: bar_comparison.png")
plt.close()

# ========== Plot 4: Top 10 Overall ==========
print(f"\n7. Generating top10_overall.png...")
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
plt.savefig(OUTPUT_DIR / 'top10_overall.png', dpi=300)
print(f"   ✓ Saved: top10_overall.png")
plt.close()

# Final summary
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Total models: {len(df)}")
for t in ['baseline', 'downsampled', 'bicubic', 'sr']:
    sub = df[df['type'] == t]
    if len(sub) > 0:
        print(f"  {t:12}: {len(sub):2} models, mean mAP50={sub['mAP50'].mean():.4f}")

if len(baseline_df) > 0:
    print(f"\n✓ Baseline included: mAP50={baseline_df['mAP50'].values[0]:.4f}")
else:
    print(f"\n✗ Warning: Baseline still missing!")

print(f"\nAll plots saved to: {OUTPUT_DIR}")
print("=" * 70)
