"""
Plot Multi-Seed Resolution vs mAP Comparison
=============================================
Generate visualization comparing multiple seed training results on the same graph.

Usage:
    python scripts/plot_multiseed_comparison.py --seeds 1 27228 80915 12345 99999
    python scripts/plot_multiseed_comparison.py --csv-files file1.csv file2.csv file3.csv
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_multiseed_resolution_vs_map50(dfs, seed_labels, output_dir):
    """
    Generate graph with multiple seed results: Resolution vs mAP@0.5

    Args:
        dfs: List of DataFrames, one per seed
        seed_labels: List of seed labels (e.g., ['seed1', 'seed27228'])
        output_dir: Output directory for plots
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    # Color palette for different seeds
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#06A77D', '#D62828', '#8338EC']
    markers = ['o', 's', '^', 'D', 'v', 'p', '*']

    # Plot each seed
    for i, (df, seed_label) in enumerate(zip(dfs, seed_labels)):
        df = df.sort_values('scale')

        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]

        ax.plot(df['scale'], df['mAP50'],
               marker=marker, linestyle='-',
               linewidth=2.5, markersize=10,
               color=color,
               label=seed_label,
               markeredgewidth=2, markeredgecolor='white')

    # Styling
    ax.set_xlabel('Downsampling Scale Factor', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=13, fontweight='bold')
    ax.set_title('YOLOv8 Performance Comparison Across Seeds and Resolutions',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Invert x-axis so higher resolution (1x) is on the left
    ax.invert_xaxis()

    # Set x-axis ticks (use first df for scale values)
    scales = sorted(dfs[0]['scale'].unique())
    ax.set_xticks(scales)
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else 'Original' for s in scales])

    # Legend
    ax.legend(loc='best', fontsize=11, framealpha=0.9)

    plt.tight_layout()
    output_path = output_dir / 'multiseed_resolution_vs_map50.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_multiseed_all_metrics(dfs, seed_labels, output_dir):
    """
    Generate 2x2 subplot showing all metrics across seeds

    Args:
        dfs: List of DataFrames
        seed_labels: List of seed labels
        output_dir: Output directory
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#06A77D', '#D62828', '#8338EC']
    markers = ['o', 's', '^', 'D', 'v', 'p', '*']

    metrics = [
        ('mAP50', 'mAP@0.5'),
        ('mAP50-95', 'mAP@0.5:0.95'),
        ('precision', 'Precision'),
        ('recall', 'Recall')
    ]

    for idx, (metric_key, metric_label) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]

        for i, (df, seed_label) in enumerate(zip(dfs, seed_labels)):
            df = df.sort_values('scale')

            if metric_key in df.columns:
                color = colors[i % len(colors)]
                marker = markers[i % len(markers)]

                ax.plot(df['scale'], df[metric_key],
                       marker=marker, linestyle='-',
                       linewidth=2, markersize=8,
                       color=color, label=seed_label,
                       markeredgewidth=1.5, markeredgecolor='white')

        ax.set_xlabel('Scale Factor', fontsize=11, fontweight='bold')
        ax.set_ylabel(metric_label, fontsize=11, fontweight='bold')
        ax.set_title(f'{metric_label} vs Resolution', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        ax.invert_xaxis()

        # Set x-axis ticks
        scales = sorted(dfs[0]['scale'].unique())
        ax.set_xticks(scales)
        ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else '1x' for s in scales])

        if idx == 0:  # Only show legend on first subplot
            ax.legend(loc='best', fontsize=9, framealpha=0.9)

    plt.tight_layout()
    output_path = output_dir / 'multiseed_all_metrics.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def plot_seed_variance(dfs, seed_labels, output_dir):
    """
    Generate graph showing mean and variance across seeds

    Args:
        dfs: List of DataFrames
        seed_labels: List of seed labels
        output_dir: Output directory
    """
    # Combine all dataframes
    all_data = []
    for df, seed_label in zip(dfs, seed_labels):
        df_copy = df.copy()
        df_copy['seed_label'] = seed_label
        all_data.append(df_copy)

    combined_df = pd.concat(all_data, ignore_index=True)

    # Calculate mean and std for each scale
    stats = combined_df.groupby('scale')['mAP50'].agg(['mean', 'std']).reset_index()
    stats = stats.sort_values('scale')

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot mean line with error bars
    ax.plot(stats['scale'], stats['mean'], 'o-',
           linewidth=2.5, markersize=10,
           color='#2E86AB', markerfacecolor='#A23B72',
           markeredgewidth=2, markeredgecolor='#2E86AB',
           label='Mean mAP@0.5')

    # Add standard deviation shading
    ax.fill_between(stats['scale'],
                    stats['mean'] - stats['std'],
                    stats['mean'] + stats['std'],
                    alpha=0.3, color='#2E86AB',
                    label='±1 Std Dev')

    # Styling
    ax.set_xlabel('Downsampling Scale Factor', fontsize=13, fontweight='bold')
    ax.set_ylabel('mAP@0.5', fontsize=13, fontweight='bold')
    ax.set_title(f'Mean Performance Across {len(dfs)} Seeds with Variance',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.invert_xaxis()

    # Set x-axis ticks
    ax.set_xticks(stats['scale'])
    ax.set_xticklabels([f'1/{int(s)}x' if s > 1 else 'Original' for s in stats['scale']])

    # Add value annotations
    for _, row in stats.iterrows():
        ax.annotate(f"{row['mean']:.3f}±{row['std']:.3f}",
                   xy=(row['scale'], row['mean']),
                   xytext=(0, 15),
                   textcoords='offset points',
                   ha='center', fontsize=9,
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3))

    ax.legend(loc='best', fontsize=11)

    plt.tight_layout()
    output_path = output_dir / 'multiseed_mean_variance.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()


def list_available_csvs(eval_dirs):
    """
    List all available multiscale comparison CSV files with their seeds

    Args:
        eval_dirs: List of directories to search

    Returns:
        List of tuples (csv_file_path, seed)
    """
    csv_info = []

    for eval_dir in eval_dirs:
        if not eval_dir.exists():
            continue

        csv_files = sorted(eval_dir.glob('multiscale_comparison_*.csv'))

        # Filter out 'latest' file
        csv_files = [f for f in csv_files if 'latest' not in f.name]

        # Read seed from each CSV
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                if 'seed' in df.columns and not df['seed'].isna().all():
                    seed = int(df['seed'].iloc[0])
                else:
                    seed = None
                csv_info.append((csv_file, seed))
            except:
                csv_info.append((csv_file, None))

    return csv_info


def main():
    parser = argparse.ArgumentParser(description='Plot Multi-Seed Resolution Comparison')

    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='Seed values to compare (will search CSV files by seed column)')
    parser.add_argument('--csv-files', type=str, nargs='+', default=None,
                        help='Specific CSV files to compare')
    parser.add_argument('--list', action='store_true',
                        help='List all available CSV files with their seeds')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: evaluation_results/)')

    args = parser.parse_args()

    # Paths
    base_dir = Path(__file__).parent.parent.resolve()
    eval_dir = base_dir / 'evaluation_results'
    eval_dir_old = base_dir / 'evaluation_results_old'
    eval_dirs = [eval_dir, eval_dir_old]  # Search both directories

    output_dir = Path(args.output_dir) if args.output_dir else eval_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("📊 Plot Multi-Seed Resolution Comparison")
    print("="*70)
    print(f"📁 Searching directories:")
    for d in eval_dirs:
        print(f"   - {d}")
    print()

    # List mode
    if args.list:
        csv_info = list_available_csvs(eval_dirs)
        if not csv_info:
            print("\n❌ No multiscale comparison CSV files found!")
            return

        print(f"📁 Found {len(csv_info)} CSV files:\n")
        for i, (csv_file, seed) in enumerate(csv_info, 1):
            seed_str = f"Seed {seed}" if seed is not None else "No seed"
            dir_name = csv_file.parent.name
            print(f"  {i}. {csv_file.name:50s} ({seed_str}) [{dir_name}]")

        print("\nUsage:")
        print(f"  python scripts/plot_multiseed_comparison.py --seeds {' '.join(str(s) for _, s in csv_info[:5] if s is not None)}")
        return

    # Collect CSV files
    csv_files = []
    seed_labels = []

    if args.csv_files:
        # Use specified CSV files
        for csv_file in args.csv_files:
            csv_path = Path(csv_file)
            if not csv_path.exists():
                print(f"❌ File not found: {csv_file}")
                continue

            # Try to read seed from CSV
            try:
                df = pd.read_csv(csv_path)
                if 'seed' in df.columns and not df['seed'].isna().all():
                    seed = int(df['seed'].iloc[0])
                    seed_labels.append(f'Seed {seed}')
                else:
                    seed_labels.append(csv_path.stem)
            except:
                seed_labels.append(csv_path.stem)

            csv_files.append(csv_path)

    elif args.seeds:
        # Find CSV files by reading seed column from each file
        csv_info = list_available_csvs(eval_dirs)

        for target_seed in args.seeds:
            found = False
            for csv_file, csv_seed in csv_info:
                if csv_seed == target_seed:
                    csv_files.append(csv_file)
                    seed_labels.append(f'Seed {target_seed}')
                    found = True
                    break

            if not found:
                print(f"⚠️  No CSV found for seed {target_seed}")

    else:
        print("❌ Error: Must specify either --seeds or --csv-files")
        print("\nUsage:")
        print("  python scripts/plot_multiseed_comparison.py --list")
        print("  python scripts/plot_multiseed_comparison.py --seeds 1 27228 80915")
        print("  python scripts/plot_multiseed_comparison.py --csv-files file1.csv file2.csv")
        return

    if not csv_files:
        print("\n❌ No CSV files found to plot!")
        print("\nTip: Use --list to see all available CSV files:")
        print("  python scripts/plot_multiseed_comparison.py --list")
        return

    print(f"📁 Found {len(csv_files)} CSV files:")
    for csv_file, label in zip(csv_files, seed_labels):
        dir_name = csv_file.parent.name
        print(f"   - {csv_file.name} ({label}) [{dir_name}]")
    print(f"📁 Output: {output_dir}\n")

    # Load all CSV files
    dfs = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            dfs.append(df)
        except Exception as e:
            print(f"❌ Error loading {csv_file}: {e}")
            return

    print(f"✅ Loaded {len(dfs)} datasets\n")

    # Generate plots
    print("📈 Generating plots...\n")

    plot_multiseed_resolution_vs_map50(dfs, seed_labels, output_dir)
    plot_multiseed_all_metrics(dfs, seed_labels, output_dir)
    plot_seed_variance(dfs, seed_labels, output_dir)

    print("\n" + "="*70)
    print("🎉 COMPLETED!")
    print("="*70)
    print(f"📊 Generated 3 multi-seed comparison plots")
    print(f"📁 Output directory: {output_dir}")
    print("\nGenerated files:")
    print("  1. multiseed_resolution_vs_map50.png - All seeds on one graph")
    print("  2. multiseed_all_metrics.png - 2x2 grid of all metrics")
    print("  3. multiseed_mean_variance.png - Mean with variance bands")


if __name__ == '__main__':
    main()
