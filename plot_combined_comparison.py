"""
Plot Combined Comparison: Downsampled vs SR vs Bicubic
======================================================
Generate visualization comparing all three model types:
- Downsampled (red X markers)
- SR Enhanced / PISA-SR (blue circles)
- Bicubic Upscaled (green triangles)

Usage:
    python plot_combined_comparison.py
    python plot_combined_comparison.py --input evaluation_results/combined_comparison_latest.csv
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_combined_comparison(df, output_dir):
    """
    Generate primary comparison graph: Downsampled vs SR vs Bicubic

    X-axis: Target resolution (scale factor)
    Y-axis: mAP@0.5

    - Downsampled models (red X): plotted at their native resolution
    - SR models (blue O): plotted at TARGET resolution after 4x upscaling
    - Bicubic models (green △): plotted at TARGET resolution after 4x upscaling
    """
    # Separate by dataset type
    downsampled = df[df['dataset_type'] == 'downsampled'].copy()
    sr_enhanced = df[df['dataset_type'] == 'sr'].copy()
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].copy()

    # Sort by target_scale
    downsampled = downsampled.sort_values('target_scale')
    sr_enhanced = sr_enhanced.sort_values('target_scale')
    bicubic_enhanced = bicubic_enhanced.sort_values('target_scale')

    fig, ax = plt.subplots(figsize=(14, 8))

    # Plot downsampled models (red X markers)
    if len(downsampled) > 0:
        ax.plot(downsampled['target_scale'], downsampled['mAP50'],
                'rx-', markersize=14, linewidth=2.5, markeredgewidth=3,
                label='Downsampled (Source)')

    # Plot SR-enhanced models (blue circles)
    if len(sr_enhanced) > 0:
        ax.plot(sr_enhanced['target_scale'], sr_enhanced['mAP50'],
                'bo-', markersize=12, linewidth=2.5, markeredgewidth=2,
                label='SR Enhanced (PISA-SR 4x)')

    # Plot Bicubic-enhanced models (green triangles)
    if len(bicubic_enhanced) > 0:
        ax.plot(bicubic_enhanced['target_scale'], bicubic_enhanced['mAP50'],
                'g^-', markersize=12, linewidth=2.5, markeredgewidth=2,
                label='Bicubic Upscaled (4x)')

    # Styling
    ax.set_xlabel('Target Resolution Scale Factor', fontsize=14, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=14, fontweight='bold')
    ax.set_title('Downsampled vs SR vs Bicubic Performance Comparison\n(4x Upscaling Methods)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=12, framealpha=0.9)

    # Invert x-axis so higher resolution (1x) is on the left
    ax.invert_xaxis()

    # Set x-axis ticks
    all_scales = sorted(set(
        downsampled['target_scale'].tolist() + 
        sr_enhanced['target_scale'].tolist() + 
        bicubic_enhanced['target_scale'].tolist()
    ))
    ax.set_xticks(all_scales)
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x (Original)' for s in all_scales])

    # Add mAP value annotations for downsampled
    for _, row in downsampled.iterrows():
        ax.annotate(f"{row['mAP50']:.3f}",
                   xy=(row['target_scale'], row['mAP50']),
                   xytext=(0, 12),
                   textcoords='offset points',
                   ha='center',
                   fontsize=9,
                   color='red',
                   fontweight='bold')

    # Add mAP value annotations for SR
    for _, row in sr_enhanced.iterrows():
        ax.annotate(f"{row['mAP50']:.3f}",
                   xy=(row['target_scale'], row['mAP50']),
                   xytext=(8, -5),
                   textcoords='offset points',
                   ha='left',
                   fontsize=9,
                   color='blue',
                   fontweight='bold')

    # Add mAP value annotations for Bicubic
    for _, row in bicubic_enhanced.iterrows():
        ax.annotate(f"{row['mAP50']:.3f}",
                   xy=(row['target_scale'], row['mAP50']),
                   xytext=(-8, -5),
                   textcoords='offset points',
                   ha='right',
                   fontsize=9,
                   color='green',
                   fontweight='bold')

    # Add explanation text
    ax.text(0.02, 0.02,
            'Red X: Models trained on downsampled images\n'
            'Blue O: Models trained on PISA-SR enhanced images\n'
            'Green △: Models trained on Bicubic upscaled images\n'
            'SR/Bicubic models plotted at TARGET resolution after 4x upscaling',
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    output_path = output_dir / 'combined_comparison_map50.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_all_metrics_comparison(df, output_dir):
    """
    Generate 2x2 subplot comparing all metrics for all three types
    """
    downsampled = df[df['dataset_type'] == 'downsampled'].sort_values('target_scale')
    sr_enhanced = df[df['dataset_type'] == 'sr'].sort_values('target_scale')
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].sort_values('target_scale')

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Downsampled vs SR vs Bicubic: All Metrics Comparison',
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
        if len(downsampled) > 0:
            ax.plot(downsampled['target_scale'], downsampled[metric_key],
                    'rx-', markersize=10, linewidth=2, markeredgewidth=2,
                    label='Downsampled')

        # Plot SR (blue circles)
        if len(sr_enhanced) > 0:
            ax.plot(sr_enhanced['target_scale'], sr_enhanced[metric_key],
                    'bo-', markersize=10, linewidth=2,
                    label='SR (PISA-SR)')

        # Plot Bicubic (green triangles)
        if len(bicubic_enhanced) > 0:
            ax.plot(bicubic_enhanced['target_scale'], bicubic_enhanced[metric_key],
                    'g^-', markersize=10, linewidth=2,
                    label='Bicubic')

        ax.set_xlabel('Target Scale Factor', fontsize=11)
        ax.set_ylabel(metric_label, fontsize=11)
        ax.set_title(metric_label, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.invert_xaxis()
        ax.legend(loc='lower right', fontsize=9)

        # Set x-axis ticks
        all_scales = sorted(set(
            downsampled['target_scale'].tolist() + 
            sr_enhanced['target_scale'].tolist() + 
            bicubic_enhanced['target_scale'].tolist()
        ))
        ax.set_xticks(all_scales)
        ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x' for s in all_scales])

    plt.tight_layout()
    output_path = output_dir / 'combined_all_metrics.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_improvement_bars(df, output_dir):
    """
    Generate bar chart showing SR and Bicubic comparison at matching resolutions
    """
    downsampled = df[df['dataset_type'] == 'downsampled'].set_index('target_scale')
    sr_enhanced = df[df['dataset_type'] == 'sr'].set_index('target_scale')
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].set_index('target_scale')

    # Find common target scales (where at least downsampled exists)
    all_target_scales = sorted(set(
        list(downsampled.index) + 
        list(sr_enhanced.index) + 
        list(bicubic_enhanced.index)
    ))

    if not all_target_scales:
        print("Warning: No target scales for comparison")
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    x = np.arange(len(all_target_scales))
    width = 0.25

    # Get values (use NaN for missing)
    downsampled_vals = [downsampled.loc[s, 'mAP50'] if s in downsampled.index else np.nan for s in all_target_scales]
    sr_vals = [sr_enhanced.loc[s, 'mAP50'] if s in sr_enhanced.index else np.nan for s in all_target_scales]
    bicubic_vals = [bicubic_enhanced.loc[s, 'mAP50'] if s in bicubic_enhanced.index else np.nan for s in all_target_scales]

    # Plot bars
    bars1 = ax.bar(x - width, downsampled_vals, width,
                   label='Downsampled', color='#E74C3C', alpha=0.8)
    bars2 = ax.bar(x, sr_vals, width,
                   label='SR (PISA-SR)', color='#3498DB', alpha=0.8)
    bars3 = ax.bar(x + width, bicubic_vals, width,
                   label='Bicubic', color='#27AE60', alpha=0.8)

    ax.set_xlabel('Target Resolution', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=13, fontweight='bold')
    ax.set_title('Downsampled vs SR vs Bicubic at Target Resolutions',
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x' for s in all_target_scales])
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if not np.isnan(height):
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=8, fontweight='bold', rotation=45)

    plt.tight_layout()
    output_path = output_dir / 'combined_improvement_bars.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_arrow_comparison(df, output_dir):
    """
    Generate plot showing SR and Bicubic improvement paths from source LR to target
    """
    sr_enhanced = df[df['dataset_type'] == 'sr'].copy()
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].copy()
    downsampled = df[df['dataset_type'] == 'downsampled'].copy()

    fig, ax = plt.subplots(figsize=(14, 8))

    # For each SR model, draw a blue arrow from source to target
    for _, row in sr_enhanced.iterrows():
        source_scale = row['scale']  # Original downsampled scale
        target_scale = row['target_scale']  # After 4x SR

        # Find source model mAP
        source_model = downsampled[downsampled['target_scale'] == source_scale]
        if len(source_model) > 0:
            source_map = source_model.iloc[0]['mAP50']
            target_map = row['mAP50']

            # Draw arrow
            ax.annotate('',
                       xy=(target_scale, target_map),
                       xytext=(source_scale, source_map),
                       arrowprops=dict(arrowstyle='->', color='blue', lw=2, alpha=0.7))

            # Label the improvement
            mid_scale = (source_scale + target_scale) / 2
            mid_map = (source_map + target_map) / 2
            improvement = target_map - source_map
            ax.text(mid_scale + 0.5, mid_map + 0.01,
                   f'SR: {improvement:+.3f}',
                   fontsize=9, color='blue', fontweight='bold',
                   ha='center')

    # For each Bicubic model, draw a green arrow from source to target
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
                       arrowprops=dict(arrowstyle='->', color='green', lw=2, alpha=0.7, 
                                      connectionstyle="arc3,rad=0.1"))

            # Label the improvement
            mid_scale = (source_scale + target_scale) / 2
            mid_map = (source_map + target_map) / 2
            improvement = target_map - source_map
            ax.text(mid_scale - 0.5, mid_map - 0.02,
                   f'Bicubic: {improvement:+.3f}',
                   fontsize=9, color='green', fontweight='bold',
                   ha='center')

    # Plot all downsampled points
    ax.scatter(downsampled['target_scale'], downsampled['mAP50'],
              s=150, c='red', marker='x', linewidths=3, label='Downsampled', zorder=5)

    # Plot SR points
    if len(sr_enhanced) > 0:
        ax.scatter(sr_enhanced['target_scale'], sr_enhanced['mAP50'],
                  s=150, c='blue', marker='o', label='SR Enhanced', zorder=5)

    # Plot Bicubic points
    if len(bicubic_enhanced) > 0:
        ax.scatter(bicubic_enhanced['target_scale'], bicubic_enhanced['mAP50'],
                  s=150, c='green', marker='^', label='Bicubic Enhanced', zorder=5)

    ax.set_xlabel('Scale Factor', fontsize=14, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=14, fontweight='bold')
    ax.set_title('Upscaling Methods Comparison: Source LR to Target Resolution\n(Arrows show enhancement paths)',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.invert_xaxis()
    ax.legend(loc='lower right', fontsize=11)

    # Set x-axis ticks
    all_scales = sorted(set(
        downsampled['target_scale'].tolist() + 
        sr_enhanced['target_scale'].tolist() + 
        bicubic_enhanced['target_scale'].tolist() + 
        sr_enhanced['scale'].tolist() + 
        bicubic_enhanced['scale'].tolist()
    ))
    ax.set_xticks(all_scales)
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x' for s in all_scales])

    plt.tight_layout()
    output_path = output_dir / 'combined_arrow_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def print_comparison_summary(df):
    """
    Print summary table comparing all three types at matching resolutions
    """
    downsampled = df[df['dataset_type'] == 'downsampled'].set_index('target_scale')
    sr_enhanced = df[df['dataset_type'] == 'sr'].set_index('target_scale')
    bicubic_enhanced = df[df['dataset_type'] == 'bicubic'].set_index('target_scale')

    print("\n" + "="*80)
    print("Combined Comparison Summary: Downsampled vs SR vs Bicubic")
    print("="*80)

    # All target scales
    all_scales = sorted(set(
        list(downsampled.index) + 
        list(sr_enhanced.index) + 
        list(bicubic_enhanced.index)
    ))

    if all_scales:
        print(f"\n{'Target':<10} {'Downsampled':<12} {'SR (PISA)':<12} {'Bicubic':<12} {'SR vs DS':<12} {'Bic vs DS':<12}")
        print("-" * 80)

        for scale in all_scales:
            d_map = downsampled.loc[scale, 'mAP50'] if scale in downsampled.index else np.nan
            s_map = sr_enhanced.loc[scale, 'mAP50'] if scale in sr_enhanced.index else np.nan
            b_map = bicubic_enhanced.loc[scale, 'mAP50'] if scale in bicubic_enhanced.index else np.nan

            sr_diff = f"{s_map - d_map:+.3f}" if not np.isnan(s_map) and not np.isnan(d_map) else "N/A"
            bic_diff = f"{b_map - d_map:+.3f}" if not np.isnan(b_map) and not np.isnan(d_map) else "N/A"

            scale_str = f"1/{int(scale)}x" if scale > 1 else "1x"
            d_str = f"{d_map:.4f}" if not np.isnan(d_map) else "N/A"
            s_str = f"{s_map:.4f}" if not np.isnan(s_map) else "N/A"
            b_str = f"{b_map:.4f}" if not np.isnan(b_map) else "N/A"

            print(f"{scale_str:<10} {d_str:<12} {s_str:<12} {b_str:<12} {sr_diff:<12} {bic_diff:<12}")

    # Print all models
    print("\n" + "="*80)
    print("All Evaluated Models")
    print("="*80)
    print(f"\n{'Model':<30} {'Type':<12} {'Scale':<8} {'Target':<8} {'mAP@0.5':<10}")
    print("-" * 80)

    for _, row in df.iterrows():
        scale_str = f"1/{int(row['scale'])}x" if row['scale'] > 1 else "1x"
        target_str = f"1/{int(row['target_scale'])}x" if row['target_scale'] > 1 else "1x"
        print(f"{row['name']:<30} {row['dataset_type']:<12} {scale_str:<8} {target_str:<8} {row['mAP50']:<10.4f}")


def main():
    parser = argparse.ArgumentParser(description='Plot Combined Comparison: Downsampled vs SR vs Bicubic')
    parser.add_argument('--input', type=str, default=None,
                        help='Input CSV file (default: latest combined_comparison CSV)')
    args = parser.parse_args()

    # Paths
    base_dir = Path(__file__).parent.parent.resolve()
    eval_dir = base_dir / 'evaluation_results'
    output_dir = eval_dir

    # Find input CSV
    if args.input:
        csv_path = Path(args.input)
    else:
        # Find latest combined_comparison CSV
        csv_files = sorted(eval_dir.glob('combined_comparison_*.csv'))
        if not csv_files:
            print("Error: No combined_comparison CSV found in evaluation_results/")
            print("   Please run evaluate_models.py --combined-comparison first")
            return
        csv_path = csv_files[-1]  # Latest file

    print("="*80)
    print("Plot Combined Comparison: Downsampled vs SR vs Bicubic")
    print("="*80)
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
    print("\n" + "="*80)
    print("Generating Plots")
    print("="*80)

    plot_combined_comparison(df, output_dir)
    plot_all_metrics_comparison(df, output_dir)
    plot_improvement_bars(df, output_dir)
    plot_arrow_comparison(df, output_dir)

    print("\n" + "="*80)
    print("COMPLETED!")
    print("="*80)
    print(f"Generated 4 visualization plots:")
    print(f"  - combined_comparison_map50.png (main comparison)")
    print(f"  - combined_all_metrics.png (4 metrics)")
    print(f"  - combined_improvement_bars.png (bar chart)")
    print(f"  - combined_arrow_comparison.png (arrow paths)")
    print(f"\nOutput directory: {output_dir}")


if __name__ == '__main__':
    main()
