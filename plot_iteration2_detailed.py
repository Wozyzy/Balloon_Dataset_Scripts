#!/usr/bin/env python3
"""
Generate detailed multi-parameter SR comparison plot for iteration_2
Similar to multiparam_sr_CLEAR.png with all individual models shown
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Paths
BASE_DIR = Path("/home/nekodu-01/Interns-Comfy-Trials/ikuru/balloon_dataset")
ITERATION_DIR = BASE_DIR / "iteration_2"
CSV_PATH = ITERATION_DIR / "evaluation_results/all_results_seed13141.csv"
OUTPUT_DIR = ITERATION_DIR / "evaluation_results"

print("=" * 70)
print("GENERATING DETAILED MULTI-PARAMETER PLOT")
print("=" * 70)

# Load results
df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} models")

# Separate by type
sr_df = df[df['type'] == 'sr'].copy()
bicubic_df = df[df['type'] == 'bicubic'].copy()
baseline_df = df[df['type'] == 'baseline'].copy()
downsampled_df = df[df['type'] == 'downsampled'].copy()

print(f"  SR: {len(sr_df)}, Bicubic: {len(bicubic_df)}, Baseline: {len(baseline_df)}, Downsampled: {len(downsampled_df)}")

# Create figure
fig, ax = plt.subplots(figsize=(14, 9))

# Define markers for lambda_pix (rows in heatmap)
pix_markers = {
    0.0: 'o',  # circle
    0.5: 's',  # square
    1.0: '^',  # triangle up
    1.5: 'D',  # diamond
}

# Define colors for lambda_sem (columns in heatmap)
sem_colors = {
    0.0: '#FFA500',  # orange
    0.5: '#FF4500',  # red-orange
    1.0: '#DC143C',  # crimson
    1.5: '#8B0000',  # dark red
}

# Plot ALL SR models as individual points
print("\nPlotting SR models...")
for _, row in sr_df.iterrows():
    pix = row['lambda_pix']
    sem = row['lambda_sem']
    target = row['target_scale']
    mAP = row['mAP50']

    marker = pix_markers.get(pix, 'o')
    color = sem_colors.get(sem, 'gray')

    ax.scatter(target, mAP, marker=marker, c=color, s=100,
               alpha=0.7, edgecolors='black', linewidths=0.5, zorder=3)

# Plot Downsampled as red X
if len(downsampled_df) > 0:
    ds = downsampled_df.sort_values('target_scale')
    for _, row in ds.iterrows():
        ax.scatter(row['target_scale'], row['mAP50'], marker='x', c='red',
                   s=400, linewidths=4, label='Downsampled' if _ == ds.index[0] else '', zorder=5)
        ax.text(row['target_scale'], row['mAP50'] - 0.015, f"{row['mAP50']:.3f}",
                ha='center', va='top', fontsize=9, fontweight='bold')

# Plot Bicubic as green triangles
if len(bicubic_df) > 0:
    bc = bicubic_df.sort_values('target_scale')
    for _, row in bc.iterrows():
        ax.scatter(row['target_scale'], row['mAP50'], marker='^', c='green',
                   s=200, edgecolors='darkgreen', linewidths=2,
                   label='Bicubic' if _ == bc.index[0] else '', zorder=4)

# Plot Baseline as large star
if len(baseline_df) > 0:
    baseline_mAP = baseline_df['mAP50'].values[0]
    ax.scatter(1, baseline_mAP, marker='*', c='gold', s=800,
               edgecolors='black', linewidths=2.5, label='Baseline', zorder=6)
    ax.text(1, baseline_mAP + 0.015, f"{baseline_mAP:.3f}",
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# Find and highlight best SR model
best_sr = sr_df.loc[sr_df['mAP50'].idxmax()]
ax.scatter(best_sr['target_scale'], best_sr['mAP50'], marker='*', c='orange',
           s=600, edgecolors='red', linewidths=2, label='Best SR', zorder=7)

# Add annotation for best SR
best_label = f"BEST:\nmAP50={best_sr['mAP50']:.4f}\n(pix={best_sr['lambda_pix']}, sem={best_sr['lambda_sem']})"
ax.annotate(best_label, xy=(best_sr['target_scale'], best_sr['mAP50']),
            xytext=(10, 10), textcoords='offset points',
            bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.8),
            fontsize=9, fontweight='bold',
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', lw=2))

# Customize plot
ax.set_xlabel('Target Resolution Scale', fontsize=14, fontweight='bold')
ax.set_ylabel('mAP@0.5', fontsize=14, fontweight='bold')
ax.set_title('Multi-Parameter SR Comparison: 56 Models\n(Clearer Visualization)',
             fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3, zorder=0)
ax.invert_xaxis()

# Set x-axis ticks and labels
x_positions = [16, 8, 4, 2, 1]
x_labels = ['16x\n(~128px)', '8x\n(~256px)', '4x\n(~512px)', '2x\n(~1024px)', '1x\n(~2048px)']
ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels, fontsize=11)

# Create custom legend
from matplotlib.lines import Line2D

# Lambda_pix markers legend
pix_legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
           markersize=8, label='pix=0.0', markeredgecolor='black'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
           markersize=8, label='pix=0.5', markeredgecolor='black'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='gray',
           markersize=8, label='pix=1.0', markeredgecolor='black'),
    Line2D([0], [0], marker='D', color='w', markerfacecolor='gray',
           markersize=8, label='pix=1.5', markeredgecolor='black'),
]

# Lambda_sem colors legend
sem_legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=sem_colors[0.0],
           markersize=8, label='sem=0.0', markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=sem_colors[0.5],
           markersize=8, label='sem=0.5', markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=sem_colors[1.0],
           markersize=8, label='sem=1.0', markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=sem_colors[1.5],
           markersize=8, label='sem=1.5', markeredgecolor='black'),
]

# Combine legends
legend1 = ax.legend(handles=pix_legend_elements, title='λ_pix (shape)',
                    loc='upper left', fontsize=9, framealpha=0.9)
ax.add_artist(legend1)

legend2 = ax.legend(handles=sem_legend_elements, title='λ_sem (color)',
                    loc='center left', fontsize=9, framealpha=0.9)
ax.add_artist(legend2)

# Add reference models legend
ref_elements = [
    Line2D([0], [0], marker='x', color='red', markersize=12,
           linewidth=0, label='Downsampled', markeredgewidth=3),
    Line2D([0], [0], marker='^', color='green', markersize=10,
           linewidth=0, label='Bicubic', markeredgewidth=2),
    Line2D([0], [0], marker='*', color='gold', markersize=15,
           linewidth=0, label='Baseline', markeredgecolor='black', markeredgewidth=2),
    Line2D([0], [0], marker='*', color='orange', markersize=12,
           linewidth=0, label='Best SR', markeredgecolor='red', markeredgewidth=2),
]
legend3 = ax.legend(handles=ref_elements, title='Reference',
                    loc='lower left', fontsize=9, framealpha=0.9)

plt.tight_layout()

# Save
output_path = OUTPUT_DIR / 'main_comparison_detailed.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n✓ Saved: {output_path}")

# Also save as CLEAR version (same name as before for consistency)
output_path2 = OUTPUT_DIR / 'multiparam_sr_CLEAR.png'
plt.savefig(output_path2, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path2}")

plt.close()

print("\n" + "=" * 70)
print("COMPLETE!")
print("=" * 70)
