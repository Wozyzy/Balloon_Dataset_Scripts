"""
Plot Downsampled vs Bicubic-Enhanced Comparison
================================================
Generate visualization comparing downsampled and Bicubic-enhanced model performance.

Usage:
    python plot_bicubic_comparison.py
    python plot_bicubic_comparison.py --input evaluation_results/bicubic_comparison_latest.csv
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_bicubic_vs_downsampled(df, output_dir):
    """
    Generate primary comparison graph: Downsampled (red X) vs Bicubic (green triangles)

    X-axis: Target resolution (scale factor)
    Y-axis: mAP@0.5

    Downsampled models are plotted at their native resolution.
    Bicubic models are plotted at their TARGET resolution (after 4x upscaling).
    """
    # Separate downsampled and Bicubic results
    downsampled = df[df['dataset_type'] == 'downsampled'].copy()
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].copy()

    # Sort by target_scale
    downsampled = downsampled.sort_values('target_scale')
    bicubic_enhanced = bicubic_enhanced.sort_values('target_scale')

    fig, ax = plt.subplots(figsize=(12, 7))

    # Plot downsampled models (red X markers)
    ax.plot(downsampled['target_scale'], downsampled['mAP50'],
            'rx-', markersize=14, linewidth=2.5, markeredgewidth=3,
            label='Downsampled (Source)')

    # Plot Bicubic-enhanced models (green triangles)
    ax.plot(bicubic_enhanced['target_scale'], bicubic_enhanced['mAP50'],
            'g^-', markersize=12, linewidth=2.5, markeredgewidth=2,
            label='Bicubic Upscaled (4x)')

    # Styling
    ax.set_xlabel('Target Resolution Scale Factor', fontsize=14, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=14, fontweight='bold')
    ax.set_title('Downsampled vs Bicubic-Enhanced Performance Comparison\n(Bicubic 4x Upscaling)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=12, framealpha=0.9)

    # Invert x-axis so higher resolution (1x) is on the left
    ax.invert_xaxis()

    # Set x-axis ticks
    all_scales = sorted(set(downsampled['target_scale'].tolist() + bicubic_enhanced['target_scale'].tolist()))
    ax.set_xticks(all_scales)
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x (Original)' for s in all_scales])

    # Add mAP value annotations for downsampled
    for _, row in downsampled.iterrows():
        ax.annotate(f"{row['mAP50']:.3f}",
                   xy=(row['target_scale'], row['mAP50']),
                   xytext=(0, 12),
                   textcoords='offset points',
                   ha='center',
                   fontsize=10,
                   color='red',
                   fontweight='bold')

    # Add mAP value annotations for Bicubic
    for _, row in bicubic_enhanced.iterrows():
        ax.annotate(f"{row['mAP50']:.3f}",
                   xy=(row['target_scale'], row['mAP50']),
                   xytext=(0, -18),
                   textcoords='offset points',
                   ha='center',
                   fontsize=10,
                   color='green',
                   fontweight='bold')

    # Add explanation text
    ax.text(0.02, 0.02,
            'Red X: Models trained on downsampled images\n'
            'Green △: Models trained on Bicubic upscaled images\n'
            'Bicubic models plotted at TARGET resolution after 4x upscaling',
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    output_path = output_dir / 'bicubic_vs_downsampled_map50.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_all_metrics_comparison(df, output_dir):
    """
    Generate 2x2 subplot comparing all metrics
    """
    downsampled = df[df['dataset_type'] == 'downsampled'].sort_values('target_scale')
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].sort_values('target_scale')

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Downsampled vs Bicubic-Enhanced: All Metrics Comparison',
                 fontsize=16, fontweight='bold')

    metrics = [
        ('mAP50', 'mAP@0.5'),
        ('mAP50-95', 'mAP@0.5:0.95'),
        ('precision', 'Precision'),
        ('recall', 'Recall')
    ]

    for idx, (metric_key, metric_label) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]

        # Plot downsampled (red X)
        ax.plot(downsampled['target_scale'], downsampled[metric_key],
                'rx-', markersize=10, linewidth=2, markeredgewidth=2,
                label='Downsampled')

        # Plot Bicubic (green triangles)
        ax.plot(bicubic_enhanced['target_scale'], bicubic_enhanced[metric_key],
                'g^-', markersize=10, linewidth=2,
                label='Bicubic Enhanced')

        ax.set_xlabel('Target Scale Factor', fontsize=11)
        ax.set_ylabel(metric_label, fontsize=11)
        ax.set_title(metric_label, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.invert_xaxis()
        ax.legend(loc='lower right', fontsize=9)

        # Set x-axis ticks
        all_scales = sorted(set(downsampled['target_scale'].tolist() + bicubic_enhanced['target_scale'].tolist()))
        ax.set_xticks(all_scales)
        ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x' for s in all_scales])

    plt.tight_layout()
    output_path = output_dir / 'bicubic_all_metrics.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_improvement_bars(df, output_dir):
    """
    Generate bar chart showing Bicubic improvement at matching resolutions
    """
    downsampled = df[df['dataset_type'] == 'downsampled'].set_index('target_scale')
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].set_index('target_scale')

    # Find common target scales
    common_scales = sorted(set(downsampled.index) & set(bicubic_enhanced.index))

    if not common_scales:
        print("Warning: No common target scales for comparison")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(common_scales))
    width = 0.35

    downsampled_vals = [downsampled.loc[s, 'mAP50'] for s in common_scales]
    bicubic_vals = [bicubic_enhanced.loc[s, 'mAP50'] for s in common_scales]

    bars1 = ax.bar(x - width/2, downsampled_vals, width,
                   label='Downsampled (Source)', color='#E74C3C', alpha=0.8)
    bars2 = ax.bar(x + width/2, bicubic_vals, width,
                   label='Bicubic Upscaled (4x)', color='#27AE60', alpha=0.8)

    ax.set_xlabel('Target Resolution', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=13, fontweight='bold')
    ax.set_title('Downsampled vs Bicubic-Enhanced at Matching Resolutions',
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x' for s in common_scales])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Calculate and display differences
    for i, (d_val, b_val, scale) in enumerate(zip(downsampled_vals, bicubic_vals, common_scales)):
        diff = b_val - d_val
        pct = (diff / d_val) * 100 if d_val > 0 else 0
        color = 'green' if diff >= 0 else 'red'
        ax.text(i, max(d_val, b_val) + 0.02,
               f'{diff:+.3f}\n({pct:+.1f}%)',
               ha='center', fontsize=9, color=color, fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / 'bicubic_improvement_bars.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_source_vs_target_comparison(df, output_dir):
    """
    Generate plot showing Bicubic improvement from source LR resolution to target
    """
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].copy()
    downsampled = df[df['dataset_type'] == 'downsampled'].copy()

    if len(bicubic_enhanced) == 0:
        print("Warning: No Bicubic models found for source-target comparison")
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    # For each Bicubic model, draw an arrow from source to target
    for _, row in bicubic_enhanced.iterrows():
        source_scale = row['scale']  # Original downsampled scale
        target_scale = row['target_scale']  # After 4x Bicubic

        # Find source model mAP
        source_model = downsampled[downsampled['target_scale'] == source_scale]
        if len(source_model) > 0:
            source_map = source_model.iloc[0]['mAP50']
            target_map = row['mAP50']

            # Draw arrow
            ax.annotate('',
                       xy=(target_scale, target_map),
                       xytext=(source_scale, source_map),
                       arrowprops=dict(arrowstyle='->', color='green', lw=2, alpha=0.7))

            # Label the improvement
            mid_scale = (source_scale + target_scale) / 2
            mid_map = (source_map + target_map) / 2
            improvement = target_map - source_map
            ax.text(mid_scale, mid_map + 0.01,
                   f'+{improvement:.3f}',
                   fontsize=10, color='green', fontweight='bold',
                   ha='center')

    # Plot all downsampled points
    ax.scatter(downsampled['target_scale'], downsampled['mAP50'],
              s=150, c='red', marker='x', linewidths=3, label='Downsampled', zorder=5)

    # Plot Bicubic points
    ax.scatter(bicubic_enhanced['target_scale'], bicubic_enhanced['mAP50'],
              s=150, c='green', marker='^', label='Bicubic Enhanced', zorder=5)

    ax.set_xlabel('Scale Factor', fontsize=14, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=14, fontweight='bold')
    ax.set_title('Bicubic Improvement: Source LR to Target Resolution\n(Arrows show Bicubic enhancement path)',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.invert_xaxis()
    ax.legend(loc='lower right', fontsize=11)

    # Set x-axis ticks
    all_scales = sorted(set(downsampled['target_scale'].tolist() + bicubic_enhanced['target_scale'].tolist() + bicubic_enhanced['scale'].tolist()))
    ax.set_xticks(all_scales)
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x' for s in all_scales])

    plt.tight_layout()
    output_path = output_dir / 'bicubic_source_target_arrows.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def print_comparison_summary(df):
    """
    Print summary table comparing downsampled vs Bicubic at matching resolutions
    """
    downsampled = df[df['dataset_type'] == 'downsampled'].set_index('target_scale')
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].set_index('target_scale')

    print("\n" + "="*70)
    print("Bicubic vs Downsampled Comparison Summary")
    print("="*70)

    # Find common target scales
    common_scales = sorted(set(downsampled.index) & set(bicubic_enhanced.index))

    if common_scales:
        print(f"\n{'Target':<12} {'Downsampled':<15} {'Bicubic':<15} {'Diff':<12} {'Improvement':<12}")
        print("-" * 70)

        for scale in common_scales:
            d_map = downsampled.loc[scale, 'mAP50']
            b_map = bicubic_enhanced.loc[scale, 'mAP50']
            diff = b_map - d_map
            pct = (diff / d_map) * 100 if d_map > 0 else 0

            scale_str = f"1/{int(scale)}x" if scale > 1 else "1x"
            print(f"{scale_str:<12} {d_map:<15.4f} {b_map:<15.4f} {diff:<+12.4f} {pct:<+.1f}%")

    # Print all models
    print("\n" + "="*70)
    print("All Evaluated Models")
    print("="*70)
    print(f"\n{'Model':<25} {'Type':<15} {'Scale':<8} {'Target':<8} {'mAP@0.5':<10}")
    print("-" * 70)

    for _, row in df.iterrows():
        scale_str = f"1/{int(row['scale'])}x" if row['scale'] > 1 else "1x"
        target_str = f"1/{int(row['target_scale'])}x" if row['target_scale'] > 1 else "1x"
        print(f"{row['name']:<25} {row['dataset_type']:<15} {scale_str:<8} {target_str:<8} {row['mAP50']:<10.4f}")


def main():
    parser = argparse.ArgumentParser(description='Plot Downsampled vs Bicubic-Enhanced Comparison')
    parser.add_argument('--input', type=str, default=None,
                        help='Input CSV file (default: latest bicubic_comparison CSV)')
    args = parser.parse_args()

    # Paths
    base_dir = Path(__file__).parent.parent.resolve()
    eval_dir = base_dir / 'evaluation_results'
    output_dir = eval_dir

    # Find input CSV
    if args.input:
        csv_path = Path(args.input)
    else:
        # Find latest bicubic_comparison CSV
        csv_files = sorted(eval_dir.glob('bicubic_comparison_*.csv'))
        if not csv_files:
            print("Error: No bicubic_comparison CSV found in evaluation_results/")
            print("   Please run evaluate_models.py --bicubic-comparison first")
            return
        csv_path = csv_files[-1]  # Latest file

    print("="*70)
    print("Plot Downsampled vs Bicubic-Enhanced Comparison")
    print("="*70)
    print(f"Input:  {csv_path}")
    print(f"Output: {output_dir}\n")

    # Load data
    try:
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} models\n")
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # Check required columns
    required_cols = ['name', 'dataset_type', 'target_scale', 'mAP50']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"Error: Missing required columns: {missing}")
        return

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Print summary
    print_comparison_summary(df)

    # Generate plots
    print("\n" + "="*70)
    print("Generating Plots")
    print("="*70)

    plot_bicubic_vs_downsampled(df, output_dir)
    plot_all_metrics_comparison(df, output_dir)
    plot_improvement_bars(df, output_dir)
    plot_source_vs_target_comparison(df, output_dir)

    print("\n" + "="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Generated 4 visualization plots")
    print(f"Output directory: {output_dir}")


if __name__ == '__main__':
    main()
