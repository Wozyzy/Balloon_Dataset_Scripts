"""
Plot Resolution vs mAP Comparison
==================================
Generate visualization graphs comparing model performance across different resolutions.
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_resolution_vs_map50(df, output_dir):
    """
    Generate primary graph: Resolution (scale factor) vs mAP@0.5

    Args:
        df: DataFrame with columns: name, scale, resolution, mAP50, etc.
        output_dir: Output directory for plots
    """
    # Sort by scale (ascending - so 1x is leftmost)
    df = df.sort_values('scale')

    fig, ax = plt.subplots(figsize=(10, 6))

    # Main line plot
    ax.plot(df['scale'], df['mAP50'], 'o-',
            linewidth=2.5, markersize=10,
            color='#2E86AB', markerfacecolor='#A23B72',
            markeredgewidth=2, markeredgecolor='#2E86AB')

    # Styling
    ax.set_xlabel('Downsampling Scale Factor', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=13, fontweight='bold')
    ax.set_title('YOLOv8 Balloon Detection Performance vs Image Resolution',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Invert x-axis so higher resolution (1x) is on the left
    ax.invert_xaxis()

    # Set x-axis ticks
    ax.set_xticks(df['scale'])
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else 'Original' for s in df['scale']])

    # Add resolution annotations
    for i, row in df.iterrows():
        ax.annotate(f"{row['resolution']}\nmAP: {row['mAP50']:.3f}",
                   xy=(row['scale'], row['mAP50']),
                   xytext=(0, 15),
                   textcoords='offset points',
                   ha='center',
                   fontsize=9,
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3))

    plt.tight_layout()
    output_path = output_dir / 'resolution_vs_map50.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_all_metrics_comparison(df, output_dir):
    """
    Generate graph showing all metrics vs resolution

    Args:
        df: DataFrame with performance metrics
        output_dir: Output directory
    """
    df = df.sort_values('scale')

    fig, ax = plt.subplots(figsize=(12, 7))

    # Plot multiple metrics
    metrics = {
        'mAP50': ('mAP@0.5', '#2E86AB'),
        'mAP50-95': ('mAP@0.5:0.95', '#A23B72'),
        'precision': ('Precision', '#F18F01'),
        'recall': ('Recall', '#C73E1D')
    }

    for metric_key, (label, color) in metrics.items():
        if metric_key in df.columns:
            ax.plot(df['scale'], df[metric_key], 'o-',
                   linewidth=2, markersize=8,
                   label=label, color=color)

    ax.set_xlabel('Downsampling Scale Factor', fontsize=13, fontweight='bold')
    ax.set_ylabel('Metric Value', fontsize=13, fontweight='bold')
    ax.set_title('YOLOv8 Performance Metrics vs Image Resolution',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.legend(loc='best', fontsize=11, framealpha=0.9)

    # Invert x-axis
    ax.invert_xaxis()
    ax.set_xticks(df['scale'])
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else 'Original' for s in df['scale']])

    plt.tight_layout()
    output_path = output_dir / 'resolution_vs_all_metrics.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_bar_comparison(df, output_dir):
    """
    Generate bar chart comparing all models

    Args:
        df: DataFrame with performance metrics
        output_dir: Output directory
    """
    df = df.sort_values('scale')

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(df))
    width = 0.35

    # Create bars for mAP@0.5 and mAP@0.5:0.95
    bars1 = ax.bar(x - width/2, df['mAP50'], width,
                   label='mAP@0.5', color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + width/2, df['mAP50-95'], width,
                   label='mAP@0.5:0.95', color='#A23B72', alpha=0.8)

    # Styling
    ax.set_xlabel('Model (Resolution)', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP Score', fontsize=13, fontweight='bold')
    ax.set_title('Model Performance Comparison Across Resolutions',
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(df['name'], rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    output_path = output_dir / 'model_comparison_bars.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_scatter_resolution(df, output_dir):
    """
    Generate scatter plot: resolution (pixels) vs mAP@0.5:0.95

    Args:
        df: DataFrame with performance metrics
        output_dir: Output directory
    """
    # Calculate pixel counts (approximate)
    pixel_counts = []
    for res in df['resolution']:
        # Extract dimensions like "~2048x2019" -> 2048 * 2019
        parts = res.replace('~', '').split('x')
        if len(parts) == 2:
            w, h = int(parts[0]), int(parts[1])
            pixel_counts.append(w * h)
        else:
            pixel_counts.append(0)

    df['pixels'] = pixel_counts

    fig, ax = plt.subplots(figsize=(10, 6))

    # Scatter plot
    scatter = ax.scatter(df['pixels'], df['mAP50-95'],
                        s=200, c=df['scale'], cmap='viridis_r',
                        alpha=0.7, edgecolors='black', linewidth=2)

    # Add labels for each point
    for i, row in df.iterrows():
        ax.annotate(row['name'],
                   xy=(row['pixels'], row['mAP50-95']),
                   xytext=(10, 5),
                   textcoords='offset points',
                   fontsize=9,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    ax.set_xlabel('Image Resolution (pixels)', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP@0.5:0.95 (COCO metric)', fontsize=13, fontweight='bold')
    ax.set_title('Detection Performance vs Image Resolution',
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Scale Factor', fontsize=11)

    plt.tight_layout()
    output_path = output_dir / 'resolution_vs_map50_95_scatter.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot Resolution vs mAP Comparison')
    parser.add_argument('--input', type=str, default=None,
                        help='Input CSV file (default: latest multiscale_comparison CSV)')
    args = parser.parse_args()

    # Paths
    base_dir = Path(__file__).parent.parent.resolve()
    eval_dir = base_dir / 'evaluation_results'
    output_dir = eval_dir

    # Find input CSV
    if args.input:
        csv_path = Path(args.input)
    else:
        # Find latest multiscale_comparison CSV
        csv_files = sorted(eval_dir.glob('multiscale_comparison_*.csv'))
        if not csv_files:
            print("❌ Error: No multiscale_comparison CSV found in evaluation_results/")
            print("   Please run evaluate_models.py --multiscale first")
            return
        csv_path = csv_files[-1]  # Latest file

    print("="*70)
    print("📊 Plot Resolution vs mAP Comparison")
    print("="*70)
    print(f"📁 Input: {csv_path}")
    print(f"📁 Output: {output_dir}\n")

    # Load data
    try:
        df = pd.read_csv(csv_path)
        print(f"✅ Loaded {len(df)} models\n")
    except Exception as e:
        print(f"❌ Error loading CSV: {e}")
        return

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate plots
    print("📈 Generating plots...\n")

    plot_resolution_vs_map50(df, output_dir)
    plot_all_metrics_comparison(df, output_dir)
    plot_bar_comparison(df, output_dir)
    plot_scatter_resolution(df, output_dir)

    print("\n" + "="*70)
    print("🎉 COMPLETED!")
    print("="*70)
    print(f"📊 Generated 4 visualization plots")
    print(f"📁 Output directory: {output_dir}")


if __name__ == '__main__':
    main()
