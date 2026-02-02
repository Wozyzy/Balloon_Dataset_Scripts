"""
Plot Multi-Parameter SR Comparison (56 Models)
===============================================
Generate comprehensive visualizations comparing:
- 5 downsampled models (red X markers)
- 3 bicubic models (green triangles)
- 48 SR models with different (lambda_pix, lambda_sem) combinations (blue markers)

Total: 56 models

Generates:
1. Main comparison graph (56 dots)
2. Parameter heatmaps per scale (3 × 4x4 grids)
3. Best configurations analysis
4. Parameter sensitivity plots

Usage:
    # Graph 1 (default seed)
    python plot_multiparam_sr_comparison.py

    # Graph 2 (different seed)
    python plot_multiparam_sr_comparison.py --input evaluation_results/multiparam_sr_comparison_seed27228_latest.csv --output-suffix seed27228
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
BASE_DIR = Path(__file__).parent.parent.resolve()
EVAL_DIR = BASE_DIR / 'evaluation_results'


def plot_main_comparison(df, output_suffix=''):
    """
    Plot main comparison graph with all 56 models.

    Args:
        df: DataFrame with evaluation results
        output_suffix: Optional suffix for output filename
    """
    print("\n" + "="*70)
    print("Plotting Main Comparison Graph (56 models)")
    print("="*70)

    fig, ax = plt.subplots(figsize=(16, 10))

    # Target scale to position mapping (for x-axis)
    scale_positions = {16: 1, 8: 2, 4: 3, 2: 4, 1: 5}
    scale_labels = {16: '16x\n(~128px)', 8: '8x\n(~256px)', 4: '4x\n(~512px)', 2: '2x\n(~1024px)', 1: '1x\n(~2048px)'}

    # Plot downsampled models (red X markers)
    downsampled = df[df['dataset_type'] == 'downsampled'].copy()
    if not downsampled.empty:
        downsampled['x_pos'] = downsampled['target_scale'].map(scale_positions)
        ax.scatter(downsampled['x_pos'], downsampled['mAP50'],
                  marker='x', s=200, c='red', linewidths=3,
                  label='Downsampled (LR)', zorder=5)

    # Plot bicubic models (green triangles)
    bicubic = df[df['dataset_type'] == 'bicubic'].copy()
    if not bicubic.empty:
        bicubic['x_pos'] = bicubic['target_scale'].map(scale_positions)
        ax.scatter(bicubic['x_pos'], bicubic['mAP50'],
                  marker='^', s=150, c='green', alpha=0.8,
                  label='Bicubic Upscaled', zorder=4)

    # Plot SR models (blue markers with varying size/alpha for parameters)
    sr = df[df['dataset_type'] == 'sr'].copy()
    if not sr.empty:
        sr['x_pos'] = sr['target_scale'].map(scale_positions)

        # Use marker size for lambda_pix and alpha for lambda_sem
        for _, row in sr.iterrows():
            pix = row['lambda_pix']
            sem = row['lambda_sem']

            # Size based on pix: 50 (pix=0.0) to 200 (pix=1.5)
            size = 50 + (pix / 1.5) * 150

            # Alpha based on sem: 0.3 (sem=0.0) to 0.9 (sem=1.5)
            alpha = 0.3 + (sem / 1.5) * 0.6

            ax.scatter(row['x_pos'], row['mAP50'],
                      marker='o', s=size, c='blue', alpha=alpha,
                      edgecolors='darkblue', linewidths=0.5, zorder=3)

        # Add dummy points for legend
        ax.scatter([], [], marker='o', s=100, c='blue', alpha=0.6,
                  label='SR (PISA-SR) - 48 combinations', zorder=3)

    # Add legend for SR parameter encoding
    legend1 = ax.legend(loc='upper left', fontsize=11, framealpha=0.95)
    ax.add_artist(legend1)

    # Add text box explaining SR marker encoding
    textstr = 'SR Marker Encoding:\n• Size ∝ λ_pix (larger = higher)\n• Opacity ∝ λ_sem (darker = higher)'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.98, 0.02, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', horizontalalignment='right', bbox=props)

    # Formatting
    ax.set_xlabel('Target Resolution Scale', fontsize=14, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=14, fontweight='bold')
    ax.set_title('Multi-Resolution Object Detection: 56-Model Comparison\n'
                 '(5 Downsampled + 3 Bicubic + 48 SR Parameter Sweep)',
                 fontsize=16, fontweight='bold', pad=20)

    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels([scale_labels[16], scale_labels[8], scale_labels[4],
                       scale_labels[2], scale_labels[1]])
    ax.tick_params(axis='both', labelsize=11)
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(df['mAP50'].min() - 0.02, df['mAP50'].max() + 0.02)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()

    # Save
    suffix = f'_{output_suffix}' if output_suffix else ''
    output_path = EVAL_DIR / f'multiparam_sr_comparison_56models{suffix}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_parameter_heatmaps(df, output_suffix=''):
    """
    Plot parameter heatmaps for each scale (3 × 4x4 grids).

    Args:
        df: DataFrame with evaluation results
        output_suffix: Optional suffix for output filename
    """
    print("\n" + "="*70)
    print("Plotting Parameter Heatmaps (3 scales)")
    print("="*70)

    sr = df[df['dataset_type'] == 'sr'].copy()
    if sr.empty:
        print("⚠️ No SR models found")
        return

    # Get unique scales
    scales = sorted(sr['target_scale'].unique())
    scale_names = {4: '16x_to_4x', 2: '8x_to_2x', 1: '4x_to_1x'}

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('SR Parameter Sensitivity: mAP@0.5 Heatmaps by Scale',
                 fontsize=16, fontweight='bold')

    for idx, target_scale in enumerate(scales):
        scale_data = sr[sr['target_scale'] == target_scale]

        # Get parameter values
        pix_values = sorted(scale_data['lambda_pix'].unique())
        sem_values = sorted(scale_data['lambda_sem'].unique())

        # Create heatmap matrix
        heatmap_matrix = np.full((len(sem_values), len(pix_values)), np.nan)

        for _, row in scale_data.iterrows():
            pix_idx = pix_values.index(row['lambda_pix'])
            sem_idx = sem_values.index(row['lambda_sem'])
            heatmap_matrix[sem_idx, pix_idx] = row['mAP50']

        # Plot
        ax = axes[idx]
        sns.heatmap(
            heatmap_matrix,
            annot=True,
            fmt='.4f',
            cmap='RdYlGn',
            vmin=df['mAP50'].min(),
            vmax=df['mAP50'].max(),
            xticklabels=[f'{p:.1f}' for p in pix_values],
            yticklabels=[f'{s:.1f}' for s in sem_values],
            cbar_kws={'label': 'mAP@0.5'},
            ax=ax,
            linewidths=0.5,
            linecolor='gray'
        )

        ax.set_xlabel('λ_pix', fontsize=12, fontweight='bold')
        ax.set_ylabel('λ_sem', fontsize=12, fontweight='bold')
        ax.set_title(f'{scale_names[target_scale]}\n(Target: {target_scale}x / ~{2048//target_scale}px)',
                    fontsize=11, fontweight='bold')

    plt.tight_layout()

    # Save
    suffix = f'_{output_suffix}' if output_suffix else ''
    output_path = EVAL_DIR / f'sr_param_heatmaps{suffix}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_best_configurations(df, output_suffix=''):
    """
    Plot top 10 SR configurations by mAP@0.5.

    Args:
        df: DataFrame with evaluation results
        output_suffix: Optional suffix for output filename
    """
    print("\n" + "="*70)
    print("Plotting Best SR Configurations")
    print("="*70)

    sr = df[df['dataset_type'] == 'sr'].copy()
    if sr.empty:
        print("⚠️ No SR models found")
        return

    # Get top 10
    top10 = sr.nlargest(10, 'mAP50')

    # Create labels
    top10['label'] = top10.apply(
        lambda row: f"{row['name'].replace('sr_', '').replace('_', ' ')}\npix={row['lambda_pix']}, sem={row['lambda_sem']}",
        axis=1
    )

    fig, ax = plt.subplots(figsize=(14, 8))

    # Bar chart
    bars = ax.barh(range(len(top10)), top10['mAP50'], color='steelblue')

    # Highlight #1
    bars[0].set_color('gold')
    bars[0].set_edgecolor('darkgoldenrod')
    bars[0].set_linewidth(2)

    # Add values
    for i, (val, label) in enumerate(zip(top10['mAP50'], top10['label'])):
        ax.text(val + 0.002, i, f'{val:.4f}', va='center', fontsize=9)

    ax.set_yticks(range(len(top10)))
    ax.set_yticklabels(top10['label'], fontsize=9)
    ax.set_xlabel('mAP@0.5', fontsize=12, fontweight='bold')
    ax.set_title('Top 10 SR Configurations (by mAP@0.5)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='x', alpha=0.3)
    ax.invert_yaxis()

    plt.tight_layout()

    # Save
    suffix = f'_{output_suffix}' if output_suffix else ''
    output_path = EVAL_DIR / f'sr_best_configs_top10{suffix}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_parameter_sensitivity(df, output_suffix=''):
    """
    Plot parameter sensitivity: mAP vs pix (averaged over sem) and mAP vs sem (averaged over pix).

    Args:
        df: DataFrame with evaluation results
        output_suffix: Optional suffix for output filename
    """
    print("\n" + "="*70)
    print("Plotting Parameter Sensitivity Analysis")
    print("="*70)

    sr = df[df['dataset_type'] == 'sr'].copy()
    if sr.empty:
        print("⚠️ No SR models found")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('SR Parameter Sensitivity Analysis',
                 fontsize=16, fontweight='bold')

    scales = sorted(sr['target_scale'].unique())
    scale_names = {4: '16x→4x', 2: '8x→2x', 1: '4x→1x'}
    colors = {4: 'blue', 2: 'green', 1: 'red'}

    # Plot 1: mAP vs lambda_pix (averaged over lambda_sem)
    ax1 = axes[0]
    for target_scale in scales:
        scale_data = sr[sr['target_scale'] == target_scale]
        pix_grouped = scale_data.groupby('lambda_pix')['mAP50'].mean().reset_index()

        ax1.plot(pix_grouped['lambda_pix'], pix_grouped['mAP50'],
                marker='o', linewidth=2, markersize=8,
                label=scale_names[target_scale],
                color=colors[target_scale])

    ax1.set_xlabel('λ_pix (averaged over λ_sem)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('mAP@0.5', fontsize=12, fontweight='bold')
    ax1.set_title('Impact of λ_pix on Performance', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot 2: mAP vs lambda_sem (averaged over lambda_pix)
    ax2 = axes[1]
    for target_scale in scales:
        scale_data = sr[sr['target_scale'] == target_scale]
        sem_grouped = scale_data.groupby('lambda_sem')['mAP50'].mean().reset_index()

        ax2.plot(sem_grouped['lambda_sem'], sem_grouped['mAP50'],
                marker='s', linewidth=2, markersize=8,
                label=scale_names[target_scale],
                color=colors[target_scale])

    ax2.set_xlabel('λ_sem (averaged over λ_pix)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('mAP@0.5', fontsize=12, fontweight='bold')
    ax2.set_title('Impact of λ_sem on Performance', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    suffix = f'_{output_suffix}' if output_suffix else ''
    output_path = EVAL_DIR / f'sr_parameter_sensitivity{suffix}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def print_statistics(df):
    """
    Print summary statistics.

    Args:
        df: DataFrame with evaluation results
    """
    print("\n" + "="*70)
    print("Summary Statistics")
    print("="*70)

    # Count by type
    print("\nModels by type:")
    print(df['dataset_type'].value_counts())

    # Best overall
    best = df.loc[df['mAP50'].idxmax()]
    print(f"\n🏆 Best Overall Model:")
    print(f"   Name:         {best['name']}")
    print(f"   Type:         {best['dataset_type']}")
    print(f"   Target scale: {best['target_scale']}x")
    if best['dataset_type'] == 'sr':
        print(f"   λ_pix:        {best['lambda_pix']}")
        print(f"   λ_sem:        {best['lambda_sem']}")
    print(f"   mAP@0.5:      {best['mAP50']:.4f}")

    # Best by type
    print("\n📊 Best by Type:")
    for dtype in ['downsampled', 'bicubic', 'sr']:
        subset = df[df['dataset_type'] == dtype]
        if not subset.empty:
            best_type = subset.loc[subset['mAP50'].idxmax()]
            print(f"\n   {dtype.upper()}:")
            print(f"      Name:     {best_type['name']}")
            print(f"      mAP@0.5:  {best_type['mAP50']:.4f}")

    # Best SR by scale
    sr = df[df['dataset_type'] == 'sr']
    if not sr.empty:
        print("\n🔬 Best SR by Scale:")
        for target_scale in sorted(sr['target_scale'].unique()):
            scale_sr = sr[sr['target_scale'] == target_scale]
            best_scale = scale_sr.loc[scale_sr['mAP50'].idxmax()]
            print(f"\n   {target_scale}x scale:")
            print(f"      Name:      {best_scale['name']}")
            print(f"      λ_pix:     {best_scale['lambda_pix']}")
            print(f"      λ_sem:     {best_scale['lambda_sem']}")
            print(f"      mAP@0.5:   {best_scale['mAP50']:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Plot Multi-Parameter SR Comparison')

    parser.add_argument('--input', type=str, default=None,
                        help='Input CSV file (default: multiparam_sr_comparison_latest.csv)')
    parser.add_argument('--output-suffix', type=str, default='',
                        help='Suffix for output filenames (e.g., "seed27228")')

    args = parser.parse_args()

    # Determine input file
    if args.input:
        csv_path = Path(args.input)
    else:
        csv_path = EVAL_DIR / 'multiparam_sr_comparison_latest.csv'

    if not csv_path.exists():
        print(f"❌ Error: Input CSV not found: {csv_path}")
        print("\nRun evaluation first:")
        print("   python scripts/evaluate_models.py --multiparam-sr-comparison")
        return

    print("="*70)
    print("Plot Multi-Parameter SR Comparison (56 Models)")
    print("="*70)
    print(f"Input:  {csv_path}")
    print(f"Output: {EVAL_DIR}/")
    if args.output_suffix:
        print(f"Suffix: {args.output_suffix}")
    print("="*70)

    # Load data
    df = pd.read_csv(csv_path)
    print(f"\nLoaded {len(df)} models")

    # Print statistics
    print_statistics(df)

    # Generate plots
    plot_main_comparison(df, args.output_suffix)
    plot_parameter_heatmaps(df, args.output_suffix)
    plot_best_configurations(df, args.output_suffix)
    plot_parameter_sensitivity(df, args.output_suffix)

    print("\n" + "="*70)
    print("✅ All visualizations generated successfully!")
    print("="*70)


if __name__ == '__main__':
    main()
