"""
Improved Multi-Parameter SR Comparison Visualization
====================================================
Clearer visualization with:
- Color for lambda_pix (distinct colors)
- Marker shape for lambda_sem (easy to distinguish)
- Annotations for best models
- Separate subplots per scale

Usage:
    python plot_multiparam_improved.py
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).parent.parent.resolve()
EVAL_DIR = BASE_DIR / 'evaluation_results'


def plot_improved_comparison(df, output_suffix=''):
    """
    Plot with clear color coding and shapes.

    Color = lambda_pix (4 colors)
    Marker = lambda_sem (4 shapes)
    """
    print("\nGenerating IMPROVED 56-model comparison plot...")

    fig, ax = plt.subplots(figsize=(18, 10))

    # Scale positions
    scale_positions = {16: 1, 8: 2, 4: 3, 2: 4, 1: 5}
    scale_labels = {
        16: '16x\n(~128px)',
        8: '8x\n(~256px)',
        4: '4x\n(~512px)',
        2: '2x\n(~1024px)',
        1: '1x\n(~2048px)'
    }

    # Color mapping for lambda_pix
    pix_colors = {
        0.0: '#fee5d9',  # Very light red
        0.5: '#fcae91',  # Light red
        1.0: '#fb6a4a',  # Medium red
        1.5: '#cb181d',  # Dark red
    }

    # Marker mapping for lambda_sem
    sem_markers = {
        0.0: 'o',   # Circle
        0.5: 's',   # Square
        1.0: '^',   # Triangle up
        1.5: 'D',   # Diamond
    }

    # Plot downsampled (red X, large)
    downsampled = df[df['dataset_type'] == 'downsampled'].copy()
    if not downsampled.empty:
        downsampled['x_pos'] = downsampled['target_scale'].map(scale_positions)
        ax.scatter(downsampled['x_pos'], downsampled['mAP50'],
                  marker='x', s=300, c='red', linewidths=4,
                  label='Downsampled', zorder=10, edgecolors='darkred')

        # Annotate downsampled
        for _, row in downsampled.iterrows():
            ax.annotate(f"{row['mAP50']:.3f}",
                       xy=(row['x_pos'], row['mAP50']),
                       xytext=(0, 15),
                       textcoords='offset points',
                       ha='center', fontsize=9, color='darkred', fontweight='bold')

    # Plot bicubic (green triangles, large)
    bicubic = df[df['dataset_type'] == 'bicubic'].copy()
    if not bicubic.empty:
        bicubic['x_pos'] = bicubic['target_scale'].map(scale_positions)
        ax.scatter(bicubic['x_pos'], bicubic['mAP50'],
                  marker='^', s=200, c='green', alpha=0.8,
                  label='Bicubic', zorder=9, edgecolors='darkgreen', linewidths=2)

        # Annotate bicubic
        for _, row in bicubic.iterrows():
            ax.annotate(f"{row['mAP50']:.3f}",
                       xy=(row['x_pos'], row['mAP50']),
                       xytext=(-20, -15),
                       textcoords='offset points',
                       ha='right', fontsize=9, color='darkgreen', fontweight='bold')

    # Plot SR models with COLOR (pix) and SHAPE (sem)
    sr = df[df['dataset_type'] == 'sr'].copy()
    if not sr.empty:
        sr['x_pos'] = sr['target_scale'].map(scale_positions)

        # Add small jitter to avoid overlap
        np.random.seed(42)
        sr['x_jitter'] = sr['x_pos'] + np.random.uniform(-0.12, 0.12, len(sr))

        for _, row in sr.iterrows():
            pix = row['lambda_pix']
            sem = row['lambda_sem']

            color = pix_colors.get(pix, 'blue')
            marker = sem_markers.get(sem, 'o')

            ax.scatter(row['x_jitter'], row['mAP50'],
                      marker=marker, s=150, c=color,
                      edgecolors='black', linewidths=1, alpha=0.9, zorder=5)

    # Find and highlight BEST SR model
    if not sr.empty:
        best_sr = sr.loc[sr['mAP50'].idxmax()]
        ax.scatter(best_sr['x_jitter'], best_sr['mAP50'],
                  marker='*', s=800, c='gold', edgecolors='red', linewidths=3,
                  label=f"Best SR: pix={best_sr['lambda_pix']}, sem={best_sr['lambda_sem']}", zorder=15)

        # Annotate best model
        ax.annotate(f"BEST!\n{best_sr['mAP50']:.3f}\npix={best_sr['lambda_pix']}, sem={best_sr['lambda_sem']}",
                   xy=(best_sr['x_jitter'], best_sr['mAP50']),
                   xytext=(30, 30),
                   textcoords='offset points',
                   ha='left', fontsize=11, color='red', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.9),
                   arrowprops=dict(arrowstyle='->', color='red', lw=2))

    # Formatting
    ax.set_xlabel('Target Resolution Scale', fontsize=15, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=15, fontweight='bold')
    ax.set_title('Multi-Parameter SR Comparison: 56 Models\n(Clearer Visualization)',
                 fontsize=17, fontweight='bold', pad=20)

    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels([scale_labels[16], scale_labels[8], scale_labels[4],
                       scale_labels[2], scale_labels[1]])
    ax.tick_params(axis='both', labelsize=12)
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(df['mAP50'].min() - 0.03, min(df['mAP50'].max() + 0.03, 1.0))
    ax.grid(True, alpha=0.3, linestyle='--')

    # Create custom legend
    legend_elements = [
        plt.Line2D([0], [0], marker='x', color='w', markerfacecolor='red',
                   markersize=15, markeredgewidth=3, markeredgecolor='red', label='Downsampled'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='green',
                   markersize=12, markeredgewidth=2, markeredgecolor='darkgreen', label='Bicubic'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='gold',
                   markersize=20, markeredgewidth=2, markeredgecolor='red', label='Best SR'),
    ]

    # Add legend for lambda_pix (color)
    legend_elements.append(plt.Line2D([0], [0], linestyle='', label=''))  # Spacer
    legend_elements.append(plt.Line2D([0], [0], linestyle='', label='λ_pix (color):'))
    for pix_val, color in pix_colors.items():
        legend_elements.append(
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color,
                      markersize=10, markeredgecolor='black', label=f'  pix={pix_val}')
        )

    # Add legend for lambda_sem (shape)
    legend_elements.append(plt.Line2D([0], [0], linestyle='', label=''))  # Spacer
    legend_elements.append(plt.Line2D([0], [0], linestyle='', label='λ_sem (shape):'))
    for sem_val, marker in sem_markers.items():
        legend_elements.append(
            plt.Line2D([0], [0], marker=marker, color='w', markerfacecolor='gray',
                      markersize=10, markeredgecolor='black', label=f'  sem={sem_val}')
        )

    ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.95)

    plt.tight_layout()

    suffix = f'_{output_suffix}' if output_suffix else ''
    output_path = EVAL_DIR / f'multiparam_sr_CLEAR{suffix}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_faceted_by_scale(df, output_suffix=''):
    """
    Create 3 subplots, one per scale, showing pix/sem grid clearly.
    """
    print("\nGenerating scale-separated comparison...")

    sr = df[df['dataset_type'] == 'sr'].copy()
    downsampled = df[df['dataset_type'] == 'downsampled'].copy()
    bicubic = df[df['dataset_type'] == 'bicubic'].copy()

    if sr.empty:
        print("No SR data found")
        return

    scales = sorted(sr['target_scale'].unique())
    scale_names = {4: '16x→4x', 2: '8x→2x', 1: '4x→1x'}

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('SR Performance by Scale: λ_pix vs λ_sem Grid',
                 fontsize=16, fontweight='bold')

    for idx, target_scale in enumerate(scales):
        ax = axes[idx]
        scale_sr = sr[sr['target_scale'] == target_scale]

        # Create matrix for visualization
        pix_values = sorted(scale_sr['lambda_pix'].unique())
        sem_values = sorted(scale_sr['lambda_sem'].unique())

        # Color map
        pix_colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(pix_values)))

        for pix_idx, pix_val in enumerate(pix_values):
            pix_data = scale_sr[scale_sr['lambda_pix'] == pix_val].sort_values('lambda_sem')

            ax.plot(pix_data['lambda_sem'], pix_data['mAP50'],
                   'o-', linewidth=2.5, markersize=10,
                   color=pix_colors[pix_idx], label=f'pix={pix_val}')

            # Annotate points
            for _, row in pix_data.iterrows():
                ax.annotate(f"{row['mAP50']:.3f}",
                           xy=(row['lambda_sem'], row['mAP50']),
                           xytext=(0, 8), textcoords='offset points',
                           ha='center', fontsize=7, alpha=0.7)

        # Add reference lines
        ds_val = downsampled[downsampled['target_scale'] == target_scale]
        if not ds_val.empty:
            ax.axhline(y=ds_val['mAP50'].values[0], color='red', linestyle='--',
                      linewidth=2, alpha=0.7, label=f'Downsampled: {ds_val["mAP50"].values[0]:.3f}')

        bc_val = bicubic[bicubic['target_scale'] == target_scale]
        if not bc_val.empty:
            ax.axhline(y=bc_val['mAP50'].values[0], color='green', linestyle='--',
                      linewidth=2, alpha=0.7, label=f'Bicubic: {bc_val["mAP50"].values[0]:.3f}')

        ax.set_xlabel('λ_sem', fontsize=12, fontweight='bold')
        ax.set_ylabel('mAP@0.5', fontsize=12, fontweight='bold')
        ax.set_title(f'{scale_names[target_scale]} (Target: {target_scale}x)',
                    fontsize=13, fontweight='bold')
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(sem_values)

    plt.tight_layout()

    suffix = f'_{output_suffix}' if output_suffix else ''
    output_path = EVAL_DIR / f'multiparam_sr_by_scale{suffix}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def print_top_models(df):
    """Print top 10 models."""
    sr = df[df['dataset_type'] == 'sr'].copy()

    print("\n" + "="*80)
    print("TOP 10 SR MODELS")
    print("="*80)

    top10 = sr.nlargest(10, 'mAP50')

    print(f"\n{'Rank':<6} {'Scale':<12} {'λ_pix':<8} {'λ_sem':<8} {'mAP@0.5':<12}")
    print("-" * 80)

    for rank, (_, row) in enumerate(top10.iterrows(), 1):
        scale_name = {4: '16x→4x', 2: '8x→2x', 1: '4x→1x'}.get(row['target_scale'], str(row['target_scale']))
        print(f"{rank:<6} {scale_name:<12} {row['lambda_pix']:<8} {row['lambda_sem']:<8} {row['mAP50']:<12.4f}")

    # Best overall
    best = top10.iloc[0]
    print("\n" + "="*80)
    print("🏆 BEST MODEL:")
    print(f"   Scale:    {best['name'].split('_')[1]}")
    print(f"   λ_pix:    {best['lambda_pix']}")
    print(f"   λ_sem:    {best['lambda_sem']}")
    print(f"   mAP@0.5:  {best['mAP50']:.4f}")

    # Comparison to baseline
    baseline = df[df['name'] == 'baseline']
    if not baseline.empty:
        improvement = ((best['mAP50'] - baseline['mAP50'].values[0]) / baseline['mAP50'].values[0]) * 100
        print(f"   vs Baseline: +{improvement:.2f}%")


def main():
    parser = argparse.ArgumentParser(description='Improved Multi-Parameter SR Visualization')
    parser.add_argument('--input', type=str, default=None,
                       help='Input CSV (default: latest)')
    parser.add_argument('--output-suffix', type=str, default='',
                       help='Output filename suffix')
    args = parser.parse_args()

    # Find input
    if args.input:
        csv_path = Path(args.input)
    else:
        csv_files = sorted(EVAL_DIR.glob('multiparam_sr_comparison_*.csv'))
        if not csv_files:
            print("Error: No CSV found")
            return
        csv_path = csv_files[-1]

    print("="*80)
    print("Improved Multi-Parameter SR Visualization")
    print("="*80)
    print(f"Input: {csv_path}")
    print()

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} models")

    # Print statistics
    print_top_models(df)

    # Generate plots
    plot_improved_comparison(df, args.output_suffix)
    plot_faceted_by_scale(df, args.output_suffix)

    print("\n" + "="*80)
    print("✅ COMPLETED!")
    print("="*80)
    print("\nGenerated plots:")
    suffix = f'_{args.output_suffix}' if args.output_suffix else ''
    print(f"  - multiparam_sr_CLEAR{suffix}.png (main plot with legend)")
    print(f"  - multiparam_sr_by_scale{suffix}.png (3 subplots per scale)")


if __name__ == '__main__':
    main()
