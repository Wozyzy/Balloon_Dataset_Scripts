"""
YOLOv8 Model Evaluation and Comparison
=======================================
Evaluate and compare baseline vs SR variant models.
Generates comprehensive metrics and visualizations.

Usage:
    python evaluate_models.py                    # Evaluate all trained models
    python evaluate_models.py --baseline-only    # Only evaluate baseline
    python evaluate_models.py --variant pix1.0_sem1.0  # Specific variant
"""

import argparse
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
from datetime import datetime


# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
RUNS_DIR = BASE_DIR / 'runs' / 'detect'
EVAL_DIR = BASE_DIR / 'evaluation_results'
DATA_YAML = BASE_DIR / 'data.yaml'

# Scale-adaptive imgsz (same as training - Phase 3)
SCALE_ADAPTIVE_IMGSZ = {
    '16x_to_4x': 320,   # 256-376px → 320 (consistent with training)
    '8x_to_2x':  640,   # ~512px → 640 (consistent with training)
    '4x_to_1x':  1280,  # ~1024px → 1280 (consistent with training)
    16: 320,   # Baseline 16x
    8:  320,   # Baseline 8x
    4:  320,   # Baseline 4x
    2:  640,   # Baseline 2x
    1:  1280,  # Baseline 1x (original)
}


# 16 parameter combinations
PARAM_GROUPS = {
    1: [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5)],
    2: [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5)],
    3: [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5)],
    4: [(1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5)],
}


def extract_metric_value(metric_value):
    """
    Extract float value from YOLO metric (handles both scalar and array/tensor).

    Args:
        metric_value: Could be float, numpy array, or torch tensor

    Returns:
        Float value
    """
    import torch

    # If it's already a scalar float/int
    if isinstance(metric_value, (float, int)):
        return float(metric_value)

    # If it's a numpy array or torch tensor
    if hasattr(metric_value, 'mean'):
        if isinstance(metric_value, torch.Tensor):
            return float(metric_value.mean().cpu().item())
        else:  # numpy array
            return float(np.mean(metric_value))

    # Fallback: try to convert directly
    try:
        return float(metric_value)
    except:
        return 0.0


def find_best_weights(exp_name):
    """
    Find best.pt weights for a given experiment.

    Args:
        exp_name: Experiment name (e.g., 'balloon_baseline')

    Returns:
        Path to best.pt or None if not found
    """
    # Try exact match first
    exp_dir = RUNS_DIR / exp_name
    if exp_dir.exists():
        best_weights = exp_dir / 'weights' / 'best.pt'
        if best_weights.exists():
            return best_weights

    # Try with numbered suffix (balloon_baseline2, balloon_baseline3, etc.)
    for suffix in range(2, 20):
        exp_dir = RUNS_DIR / f'{exp_name}{suffix}'
        if exp_dir.exists():
            best_weights = exp_dir / 'weights' / 'best.pt'
            if best_weights.exists():
                return best_weights

    return None


def evaluate_model(name, weights_path, data_yaml_path, imgsz=None):
    """
    Evaluate a single model.

    Args:
        name: Model name for display
        weights_path: Path to best.pt
        data_yaml_path: Path to data.yaml
        imgsz: Image size for evaluation (default: 640, or scale-adaptive)

    Returns:
        Dictionary of metrics or None if failed
    """
    print(f"\n{'='*70}")
    print(f"Evaluating: {name}")
    print(f"{'='*70}")
    print(f"Weights: {weights_path}")
    print(f"Data:    {data_yaml_path}")
    if imgsz:
        print(f"Imgsz:   {imgsz}")

    try:
        # Load model
        model = YOLO(weights_path)

        # Run validation with scale-adaptive imgsz
        val_kwargs = {'data': str(data_yaml_path), 'verbose': False}
        if imgsz:
            val_kwargs['imgsz'] = imgsz

        results = model.val(**val_kwargs)

        # Extract metrics using robust helper
        metrics = {
            'name': name,
            'mAP50': float(results.box.map50),
            'mAP50-95': float(results.box.map),
            'precision': extract_metric_value(results.box.p),
            'recall': extract_metric_value(results.box.r),
            'weights_path': str(weights_path),
        }

        print(f"✅ Results:")
        print(f"   mAP@0.5:      {metrics['mAP50']:.4f}")
        print(f"   mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
        print(f"   Precision:    {metrics['precision']:.4f}")
        print(f"   Recall:       {metrics['recall']:.4f}")

        return metrics

    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        return None


def evaluate_sr_comparison(seed=None):
    """
    Evaluate downsampled models AND SR-enhanced models for comparison.

    Evaluates:
    - Downsampled (5): baseline (1x), lr_2x, lr_4x, lr_8x, lr_16x
    - SR Enhanced (3): sr_16x_to_4x, sr_8x_to_2x, sr_4x_to_1x

    Args:
        seed: Optional seed value to evaluate models trained with specific seed

    Returns:
        List of metric dictionaries with dataset_type and target_scale metadata
    """
    results = []

    # Resolution mapping
    resolutions = {
        1: '~2048x2019',
        2: '~1024x1010',
        4: '~512x505',
        8: '~256x252',
        16: '~128x126'
    }

    # SR configurations: key -> (source_scale, target_scale, data_yaml)
    sr_configs = {
        '16x_to_4x': {'source_scale': 16, 'target_scale': 4, 'target_resolution': '~512px'},
        '8x_to_2x': {'source_scale': 8, 'target_scale': 2, 'target_resolution': '~1024px'},
        '4x_to_1x': {'source_scale': 4, 'target_scale': 1, 'target_resolution': '~2048px'},
    }

    # ========== DOWNSAMPLED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating DOWNSAMPLED Models")
    print("="*70)

    # Baseline (1x)
    if seed is not None:
        baseline_exp_name = f'balloon_baseline_seed{seed}'
    else:
        baseline_exp_name = 'balloon_baseline'

    baseline_weights = find_best_weights(baseline_exp_name)
    if baseline_weights:
        baseline_name = f'baseline_seed{seed}' if seed is not None else 'baseline'
        baseline_metrics = evaluate_model(baseline_name, baseline_weights, DATA_YAML)
        if baseline_metrics:
            baseline_metrics['dataset_type'] = 'downsampled'
            baseline_metrics['scale'] = 1
            baseline_metrics['target_scale'] = 1
            baseline_metrics['resolution'] = resolutions[1]
            baseline_metrics['resolution_px'] = 2048
            if seed is not None:
                baseline_metrics['seed'] = seed
            results.append(baseline_metrics)
    else:
        print(f"Warning: Baseline model not found ({baseline_exp_name})")

    # Downsampled models (2x, 4x, 8x, 16x)
    for scale in [2, 4, 8, 16]:
        if seed is not None:
            exp_name = f'balloon_lr_{scale}x_seed{seed}'
        else:
            exp_name = f'balloon_lr_{scale}x'

        if scale == 4:
            data_yaml_path = BASE_DIR / 'data_lr_4x.yaml'
        else:
            data_yaml_path = BASE_DIR / f'data_lr_{scale}x.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping 1/{scale}x scale: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping 1/{scale}x scale: data.yaml not found")
            continue

        model_name = f'lr_{scale}x_seed{seed}' if seed is not None else f'lr_{scale}x'
        metrics = evaluate_model(model_name, weights_path, data_yaml_path)
        if metrics:
            metrics['dataset_type'] = 'downsampled'
            metrics['scale'] = scale
            metrics['target_scale'] = scale
            metrics['resolution'] = resolutions[scale]
            metrics['resolution_px'] = int(2048 / scale)
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    # ========== SR ENHANCED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating SR-ENHANCED Models")
    print("="*70)

    for sr_key, sr_config in sr_configs.items():
        if seed is not None and seed != 42:
            exp_name = f'balloon_sr_{sr_key}_seed{seed}'
        else:
            exp_name = f'balloon_sr_{sr_key}'

        data_yaml_path = BASE_DIR / f'data_sr_{sr_key}.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping SR {sr_key}: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping SR {sr_key}: data.yaml not found")
            continue

        model_name = f'sr_{sr_key}_seed{seed}' if seed is not None and seed != 42 else f'sr_{sr_key}'
        metrics = evaluate_model(model_name, weights_path, data_yaml_path)
        if metrics:
            metrics['dataset_type'] = 'sr'
            metrics['scale'] = sr_config['source_scale']
            metrics['target_scale'] = sr_config['target_scale']
            metrics['resolution'] = sr_config['target_resolution']
            metrics['resolution_px'] = int(2048 / sr_config['target_scale'])
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    return results


def evaluate_bicubic_comparison(seed=None):
    """
    Evaluate downsampled models AND Bicubic-enhanced models for comparison.

    Evaluates:
    - Downsampled (5): baseline (1x), lr_2x, lr_4x, lr_8x, lr_16x
    - Bicubic Enhanced (3): bicubic_16x_to_4x, bicubic_8x_to_2x, bicubic_4x_to_1x

    Args:
        seed: Optional seed value to evaluate models trained with specific seed

    Returns:
        List of metric dictionaries with dataset_type and target_scale metadata
    """
    results = []

    # Resolution mapping
    resolutions = {
        1: '~2048x2019',
        2: '~1024x1010',
        4: '~512x505',
        8: '~256x252',
        16: '~128x126'
    }

    # Bicubic configurations: key -> (source_scale, target_scale, data_yaml)
    bicubic_configs = {
        '16x_to_4x': {'source_scale': 16, 'target_scale': 4, 'target_resolution': '~512px'},
        '8x_to_2x': {'source_scale': 8, 'target_scale': 2, 'target_resolution': '~1024px'},
        '4x_to_1x': {'source_scale': 4, 'target_scale': 1, 'target_resolution': '~2048px'},
    }

    # ========== DOWNSAMPLED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating DOWNSAMPLED Models")
    print("="*70)

    # Baseline (1x)
    if seed is not None:
        baseline_exp_name = f'balloon_baseline_seed{seed}'
    else:
        baseline_exp_name = 'balloon_baseline'

    baseline_weights = find_best_weights(baseline_exp_name)
    if baseline_weights:
        baseline_name = f'baseline_seed{seed}' if seed is not None else 'baseline'
        baseline_metrics = evaluate_model(baseline_name, baseline_weights, DATA_YAML)
        if baseline_metrics:
            baseline_metrics['dataset_type'] = 'downsampled'
            baseline_metrics['scale'] = 1
            baseline_metrics['target_scale'] = 1
            baseline_metrics['resolution'] = resolutions[1]
            baseline_metrics['resolution_px'] = 2048
            if seed is not None:
                baseline_metrics['seed'] = seed
            results.append(baseline_metrics)
    else:
        print(f"Warning: Baseline model not found ({baseline_exp_name})")

    # Downsampled models (2x, 4x, 8x, 16x)
    for scale in [2, 4, 8, 16]:
        if seed is not None:
            exp_name = f'balloon_lr_{scale}x_seed{seed}'
        else:
            exp_name = f'balloon_lr_{scale}x'

        if scale == 4:
            data_yaml_path = BASE_DIR / 'data_lr_4x.yaml'
        else:
            data_yaml_path = BASE_DIR / f'data_lr_{scale}x.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping 1/{scale}x scale: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping 1/{scale}x scale: data.yaml not found")
            continue

        model_name = f'lr_{scale}x_seed{seed}' if seed is not None else f'lr_{scale}x'
        metrics = evaluate_model(model_name, weights_path, data_yaml_path)
        if metrics:
            metrics['dataset_type'] = 'downsampled'
            metrics['scale'] = scale
            metrics['target_scale'] = scale
            metrics['resolution'] = resolutions[scale]
            metrics['resolution_px'] = int(2048 / scale)
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    # ========== BICUBIC ENHANCED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating BICUBIC-ENHANCED Models")
    print("="*70)

    for bicubic_key, bicubic_config in bicubic_configs.items():
        if seed is not None and seed != 42:
            exp_name = f'balloon_bicubic_{bicubic_key}_seed{seed}'
        else:
            exp_name = f'balloon_bicubic_{bicubic_key}'

        data_yaml_path = BASE_DIR / f'data_bicubic_{bicubic_key}.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping Bicubic {bicubic_key}: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping Bicubic {bicubic_key}: data.yaml not found")
            continue

        model_name = f'bicubic_{bicubic_key}_seed{seed}' if seed is not None and seed != 42 else f'bicubic_{bicubic_key}'
        metrics = evaluate_model(model_name, weights_path, data_yaml_path)
        if metrics:
            metrics['dataset_type'] = 'bicubic'
            metrics['scale'] = bicubic_config['source_scale']
            metrics['target_scale'] = bicubic_config['target_scale']
            metrics['resolution'] = bicubic_config['target_resolution']
            metrics['resolution_px'] = int(2048 / bicubic_config['target_scale'])
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    return results


def evaluate_combined_comparison(seed=None):
    """
    Evaluate ALL models: Downsampled + SR-enhanced + Bicubic-enhanced for combined comparison.

    Evaluates:
    - Downsampled (5): baseline (1x), lr_2x, lr_4x, lr_8x, lr_16x
    - SR Enhanced (3): sr_16x_to_4x, sr_8x_to_2x, sr_4x_to_1x
    - Bicubic Enhanced (3): bicubic_16x_to_4x, bicubic_8x_to_2x, bicubic_4x_to_1x

    Args:
        seed: Optional seed value to evaluate models trained with specific seed

    Returns:
        List of metric dictionaries with dataset_type and target_scale metadata
    """
    results = []

    # Resolution mapping
    resolutions = {
        1: '~2048x2019',
        2: '~1024x1010',
        4: '~512x505',
        8: '~256x252',
        16: '~128x126'
    }

    # SR configurations
    sr_configs = {
        '16x_to_4x': {'source_scale': 16, 'target_scale': 4, 'target_resolution': '~512px'},
        '8x_to_2x': {'source_scale': 8, 'target_scale': 2, 'target_resolution': '~1024px'},
        '4x_to_1x': {'source_scale': 4, 'target_scale': 1, 'target_resolution': '~2048px'},
    }

    # Bicubic configurations
    bicubic_configs = {
        '16x_to_4x': {'source_scale': 16, 'target_scale': 4, 'target_resolution': '~512px'},
        '8x_to_2x': {'source_scale': 8, 'target_scale': 2, 'target_resolution': '~1024px'},
        '4x_to_1x': {'source_scale': 4, 'target_scale': 1, 'target_resolution': '~2048px'},
    }

    # ========== DOWNSAMPLED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating DOWNSAMPLED Models")
    print("="*70)

    # Baseline (1x)
    if seed is not None:
        baseline_exp_name = f'balloon_baseline_seed{seed}'
    else:
        baseline_exp_name = 'balloon_baseline'

    baseline_weights = find_best_weights(baseline_exp_name)
    if baseline_weights:
        baseline_name = f'baseline_seed{seed}' if seed is not None else 'baseline'
        baseline_metrics = evaluate_model(baseline_name, baseline_weights, DATA_YAML)
        if baseline_metrics:
            baseline_metrics['dataset_type'] = 'downsampled'
            baseline_metrics['scale'] = 1
            baseline_metrics['target_scale'] = 1
            baseline_metrics['resolution'] = resolutions[1]
            baseline_metrics['resolution_px'] = 2048
            if seed is not None:
                baseline_metrics['seed'] = seed
            results.append(baseline_metrics)
    else:
        print(f"Warning: Baseline model not found ({baseline_exp_name})")

    # Downsampled models (2x, 4x, 8x, 16x)
    for scale in [2, 4, 8, 16]:
        if seed is not None:
            exp_name = f'balloon_lr_{scale}x_seed{seed}'
        else:
            exp_name = f'balloon_lr_{scale}x'

        if scale == 4:
            data_yaml_path = BASE_DIR / 'data_lr_4x.yaml'
        else:
            data_yaml_path = BASE_DIR / f'data_lr_{scale}x.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping 1/{scale}x scale: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping 1/{scale}x scale: data.yaml not found")
            continue

        model_name = f'lr_{scale}x_seed{seed}' if seed is not None else f'lr_{scale}x'
        metrics = evaluate_model(model_name, weights_path, data_yaml_path)
        if metrics:
            metrics['dataset_type'] = 'downsampled'
            metrics['scale'] = scale
            metrics['target_scale'] = scale
            metrics['resolution'] = resolutions[scale]
            metrics['resolution_px'] = int(2048 / scale)
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    # ========== SR ENHANCED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating SR-ENHANCED Models (PISA-SR)")
    print("="*70)

    for sr_key, sr_config in sr_configs.items():
        if seed is not None and seed != 42:
            exp_name = f'balloon_sr_{sr_key}_seed{seed}'
        else:
            exp_name = f'balloon_sr_{sr_key}'

        data_yaml_path = BASE_DIR / f'data_sr_{sr_key}.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping SR {sr_key}: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping SR {sr_key}: data.yaml not found")
            continue

        model_name = f'sr_{sr_key}_seed{seed}' if seed is not None and seed != 42 else f'sr_{sr_key}'
        metrics = evaluate_model(model_name, weights_path, data_yaml_path)
        if metrics:
            metrics['dataset_type'] = 'sr'
            metrics['scale'] = sr_config['source_scale']
            metrics['target_scale'] = sr_config['target_scale']
            metrics['resolution'] = sr_config['target_resolution']
            metrics['resolution_px'] = int(2048 / sr_config['target_scale'])
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    # ========== BICUBIC ENHANCED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating BICUBIC-ENHANCED Models")
    print("="*70)

    for bicubic_key, bicubic_config in bicubic_configs.items():
        if seed is not None and seed != 42:
            exp_name = f'balloon_bicubic_{bicubic_key}_seed{seed}'
        else:
            exp_name = f'balloon_bicubic_{bicubic_key}'

        data_yaml_path = BASE_DIR / f'data_bicubic_{bicubic_key}.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping Bicubic {bicubic_key}: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping Bicubic {bicubic_key}: data.yaml not found")
            continue

        model_name = f'bicubic_{bicubic_key}_seed{seed}' if seed is not None and seed != 42 else f'bicubic_{bicubic_key}'
        metrics = evaluate_model(model_name, weights_path, data_yaml_path)
        if metrics:
            metrics['dataset_type'] = 'bicubic'
            metrics['scale'] = bicubic_config['source_scale']
            metrics['target_scale'] = bicubic_config['target_scale']
            metrics['resolution'] = bicubic_config['target_resolution']
            metrics['resolution_px'] = int(2048 / bicubic_config['target_scale'])
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    return results


def evaluate_multiparam_sr_comparison(seed=None):
    """
    Evaluate ALL models for multi-parameter SR comparison: Downsampled + Bicubic + 48 SR variants.

    Evaluates:
    - Downsampled (5): baseline (1x), lr_2x, lr_4x, lr_8x, lr_16x
    - Bicubic Enhanced (3): bicubic_16x_to_4x, bicubic_8x_to_2x, bicubic_4x_to_1x
    - SR Enhanced (48): All 16 (pix, sem) combinations × 3 scales

    Total: 56 models

    Args:
        seed: Optional seed value to evaluate downsampled models trained with specific seed

    Returns:
        List of metric dictionaries with dataset_type, scale, target_scale, lambda_pix, lambda_sem metadata
    """
    results = []

    # Resolution mapping
    resolutions = {
        1: '~2048x2019',
        2: '~1024x1010',
        4: '~512x505',
        8: '~256x252',
        16: '~128x126'
    }

    # SR scale configurations
    sr_scales = {
        '16x_to_4x': {'source_scale': 16, 'target_scale': 4, 'target_resolution': '~512px'},
        '8x_to_2x': {'source_scale': 8, 'target_scale': 2, 'target_resolution': '~1024px'},
        '4x_to_1x': {'source_scale': 4, 'target_scale': 1, 'target_resolution': '~2048px'},
    }

    # Bicubic configurations
    bicubic_configs = {
        '16x_to_4x': {'source_scale': 16, 'target_scale': 4, 'target_resolution': '~512px'},
        '8x_to_2x': {'source_scale': 8, 'target_scale': 2, 'target_resolution': '~1024px'},
        '4x_to_1x': {'source_scale': 4, 'target_scale': 1, 'target_resolution': '~2048px'},
    }

    # ========== DOWNSAMPLED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating DOWNSAMPLED Models")
    print("="*70)

    # Baseline (1x)
    if seed is not None:
        baseline_exp_name = f'balloon_baseline_seed{seed}'
    else:
        baseline_exp_name = 'balloon_baseline'

    baseline_weights = find_best_weights(baseline_exp_name)
    if baseline_weights:
        baseline_name = f'baseline_seed{seed}' if seed is not None else 'baseline'

        # Use scale-adaptive imgsz for baseline (1x = 1280)
        imgsz = SCALE_ADAPTIVE_IMGSZ.get(1, 1280)
        baseline_metrics = evaluate_model(baseline_name, baseline_weights, DATA_YAML, imgsz=imgsz)
        if baseline_metrics:
            baseline_metrics['dataset_type'] = 'downsampled'
            baseline_metrics['scale'] = 1
            baseline_metrics['target_scale'] = 1
            baseline_metrics['lambda_pix'] = None
            baseline_metrics['lambda_sem'] = None
            baseline_metrics['resolution'] = resolutions[1]
            baseline_metrics['resolution_px'] = 2048
            if seed is not None:
                baseline_metrics['seed'] = seed
            results.append(baseline_metrics)
    else:
        print(f"Warning: Baseline model not found ({baseline_exp_name})")

    # Downsampled models (2x, 4x, 8x, 16x)
    for scale in [2, 4, 8, 16]:
        if seed is not None:
            exp_name = f'balloon_lr_{scale}x_seed{seed}'
        else:
            exp_name = f'balloon_lr_{scale}x'

        if scale == 4:
            data_yaml_path = BASE_DIR / 'data_lr_4x.yaml'
        else:
            data_yaml_path = BASE_DIR / f'data_lr_{scale}x.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping 1/{scale}x scale: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping 1/{scale}x scale: data.yaml not found")
            continue

        model_name = f'lr_{scale}x_seed{seed}' if seed is not None else f'lr_{scale}x'

        # Use scale-adaptive imgsz (same as training)
        imgsz = SCALE_ADAPTIVE_IMGSZ.get(scale, 640)
        metrics = evaluate_model(model_name, weights_path, data_yaml_path, imgsz=imgsz)
        if metrics:
            metrics['dataset_type'] = 'downsampled'
            metrics['scale'] = scale
            metrics['target_scale'] = scale
            metrics['lambda_pix'] = None
            metrics['lambda_sem'] = None
            metrics['resolution'] = resolutions[scale]
            metrics['resolution_px'] = int(2048 / scale)
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    # ========== BICUBIC ENHANCED MODELS ==========
    print("\n" + "="*70)
    print("Evaluating BICUBIC-ENHANCED Models (3 models)")
    print("="*70)

    for bicubic_key, bicubic_config in bicubic_configs.items():
        # Bicubic models always use seed=42, not affected by seed parameter
        exp_name = f'balloon_bicubic_{bicubic_key}'
        data_yaml_path = BASE_DIR / f'data_bicubic_{bicubic_key}.yaml'

        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\nSkipping Bicubic {bicubic_key}: model not trained yet")
            continue

        if not data_yaml_path.exists():
            print(f"\nSkipping Bicubic {bicubic_key}: data.yaml not found")
            continue

        model_name = f'bicubic_{bicubic_key}'

        # Use scale-adaptive imgsz (same as training)
        imgsz = SCALE_ADAPTIVE_IMGSZ.get(bicubic_key, 640)
        metrics = evaluate_model(model_name, weights_path, data_yaml_path, imgsz=imgsz)
        if metrics:
            metrics['dataset_type'] = 'bicubic'
            metrics['scale'] = bicubic_config['source_scale']
            metrics['target_scale'] = bicubic_config['target_scale']
            metrics['lambda_pix'] = None
            metrics['lambda_sem'] = None
            metrics['resolution'] = bicubic_config['target_resolution']
            metrics['resolution_px'] = int(2048 / bicubic_config['target_scale'])
            results.append(metrics)

    # ========== SR MULTI-PARAMETER MODELS (48 models) ==========
    print("\n" + "="*70)
    print("Evaluating SR MULTI-PARAMETER Models (48 models)")
    print("="*70)

    # Collect all 16 parameter combinations
    all_param_combinations = []
    for group_params in PARAM_GROUPS.values():
        all_param_combinations.extend(group_params)

    total_sr_models = len(sr_scales) * len(all_param_combinations)
    sr_count = 0

    for sr_key, sr_config in sr_scales.items():
        print(f"\n  Scale: {sr_key} (16 parameter combinations)")

        for lambda_pix, lambda_sem in all_param_combinations:
            sr_count += 1
            
            # Build experiment name with optional seed suffix
            base_exp_name = f'balloon_sr_{sr_key}_pix{lambda_pix}_sem{lambda_sem}'
            if seed is not None and seed != 42:
                exp_name = f'{base_exp_name}_seed{seed}'
            else:
                exp_name = base_exp_name
            
            data_yaml_path = BASE_DIR / f'data_sr_{sr_key}_pix{lambda_pix}_sem{lambda_sem}.yaml'

            # Try seed-specific model first, then fall back to default
            weights_path = find_best_weights(exp_name)
            if not weights_path and seed is not None and seed != 42:
                # Fall back to default (no seed suffix)
                weights_path = find_best_weights(base_exp_name)
                if weights_path:
                    print(f"    [{sr_count}/{total_sr_models}] Using default model (no seed-specific model found)")
            
            if not weights_path:
                print(f"    [{sr_count}/{total_sr_models}] Skipping pix={lambda_pix}, sem={lambda_sem}: model not trained")
                continue

            if not data_yaml_path.exists():
                print(f"    [{sr_count}/{total_sr_models}] Skipping pix={lambda_pix}, sem={lambda_sem}: data.yaml not found")
                continue

            model_name = f'sr_{sr_key}_pix{lambda_pix}_sem{lambda_sem}'
            if seed is not None and seed != 42:
                model_name = f'{model_name}_seed{seed}'

            # Use scale-adaptive imgsz for evaluation (same as training)
            imgsz = SCALE_ADAPTIVE_IMGSZ.get(sr_key, 640)
            metrics = evaluate_model(model_name, weights_path, data_yaml_path, imgsz=imgsz)
            if metrics:
                metrics['dataset_type'] = 'sr'
                metrics['scale'] = sr_config['source_scale']
                metrics['target_scale'] = sr_config['target_scale']
                metrics['lambda_pix'] = lambda_pix
                metrics['lambda_sem'] = lambda_sem
                metrics['resolution'] = sr_config['target_resolution']
                metrics['resolution_px'] = int(2048 / sr_config['target_scale'])
                if seed is not None:
                    metrics['seed'] = seed
                results.append(metrics)
                print(f"    [{sr_count}/{total_sr_models}] ✅ pix={lambda_pix}, sem={lambda_sem}: mAP50={metrics['mAP50']:.4f}")

    print(f"\n  Total SR models evaluated: {sum(1 for r in results if r['dataset_type'] == 'sr')}/48")

    return results


def evaluate_multiscale_models(seed=None):
    """
    Evaluate baseline + 4 downsampled resolution models.

    Args:
        seed: Optional seed value to evaluate models trained with specific seed

    Returns:
        List of metric dictionaries with scale metadata
    """
    results = []

    # Resolution estimates
    resolutions = {
        1: '~2048x2019',
        2: '~1024x1010',
        4: '~512x505',
        8: '~256x252',
        16: '~128x126'
    }

    # Evaluate baseline (original resolution)
    print("\n" + "="*70)
    if seed is not None:
        print(f"Evaluating Baseline Model (Original Resolution, Seed: {seed})")
    else:
        print("Evaluating Baseline Model (Original Resolution)")
    print("="*70)

    # Look for seed-specific baseline if seed is provided
    if seed is not None:
        baseline_exp_name = f'balloon_baseline_seed{seed}'
    else:
        baseline_exp_name = 'balloon_baseline'

    baseline_weights = find_best_weights(baseline_exp_name)
    if baseline_weights:
        baseline_name = f'baseline_seed{seed}' if seed is not None else 'baseline'
        baseline_metrics = evaluate_model(baseline_name, baseline_weights, DATA_YAML)
        if baseline_metrics:
            baseline_metrics['scale'] = 1
            baseline_metrics['resolution'] = resolutions[1]
            if seed is not None:
                baseline_metrics['seed'] = seed
            results.append(baseline_metrics)
    else:
        if seed is not None:
            print(f"⚠️ Baseline model with seed {seed} not found ({baseline_exp_name})")
        else:
            print("⚠️ Baseline model not found")

    # Evaluate downsampled models
    print("\n" + "="*70)
    if seed is not None:
        print(f"Evaluating Downsampled Resolution Models (Seed: {seed})")
    else:
        print("Evaluating Downsampled Resolution Models")
    print("="*70)

    scales = [2, 4, 8, 16]

    for scale in scales:
        # Determine experiment name with or without seed suffix
        if seed is not None:
            exp_name = f'balloon_lr_{scale}x_seed{seed}'
        else:
            exp_name = f'balloon_lr_{scale}x'

        # Determine data.yaml path
        if scale == 4:
            data_yaml_path = BASE_DIR / 'data_lr_4x.yaml'
        else:
            data_yaml_path = BASE_DIR / f'data_lr_{scale}x.yaml'

        # Check if model exists
        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\n⏭️ Skipping 1/{scale}x scale: model not trained yet")
            continue

        # Check if data.yaml exists
        if not data_yaml_path.exists():
            print(f"\n⏭️ Skipping 1/{scale}x scale: data.yaml not found")
            continue

        # Evaluate
        model_name = f'lr_{scale}x_seed{seed}' if seed is not None else f'lr_{scale}x'
        metrics = evaluate_model(model_name, weights_path, data_yaml_path)
        if metrics:
            metrics['scale'] = scale
            metrics['resolution'] = resolutions[scale]
            if seed is not None:
                metrics['seed'] = seed
            results.append(metrics)

    return results


def evaluate_all_models(baseline_only=False, specific_variant=None):
    """
    Evaluate all trained models.

    Args:
        baseline_only: Only evaluate baseline model
        specific_variant: Evaluate specific variant (e.g., 'pix1.0_sem1.0')

    Returns:
        List of metric dictionaries
    """
    results = []

    # Evaluate baseline
    print("\n" + "="*70)
    print("Evaluating Baseline Model")
    print("="*70)

    baseline_weights = find_best_weights('balloon_baseline')
    if baseline_weights:
        baseline_metrics = evaluate_model('baseline', baseline_weights, DATA_YAML)
        if baseline_metrics:
            results.append(baseline_metrics)
    else:
        print("⚠️ Baseline model not found. Train it first:")
        print("   python scripts/train_yolo_baseline.py")

    if baseline_only:
        return results

    # Evaluate SR variants
    print("\n" + "="*70)
    print("Evaluating SR Variants")
    print("="*70)

    all_configs = []
    for group_configs in PARAM_GROUPS.values():
        all_configs.extend(group_configs)

    for pix, sem in all_configs:
        variant_name = f'pix{pix}_sem{sem}'

        # Skip if specific variant requested and this isn't it
        if specific_variant and variant_name != specific_variant:
            continue

        exp_name = f'balloon_sr_{variant_name}'
        data_yaml_path = BASE_DIR / f'data_sr_{variant_name}.yaml'

        # Check if model exists
        weights_path = find_best_weights(exp_name)
        if not weights_path:
            print(f"\n⏭️ Skipping {variant_name}: model not trained yet")
            continue

        # Check if data.yaml exists
        if not data_yaml_path.exists():
            print(f"\n⏭️ Skipping {variant_name}: data.yaml not found")
            continue

        # Evaluate
        metrics = evaluate_model(variant_name, weights_path, data_yaml_path)
        if metrics:
            metrics['pix'] = pix
            metrics['sem'] = sem
            results.append(metrics)

    return results


def save_results(results, multiscale=False, sr_comparison=False, bicubic_comparison=False, combined_comparison=False, multiparam_sr_comparison=False):
    """
    Save evaluation results to CSV and JSON.

    Args:
        results: List of metric dictionaries
        multiscale: If True, save as multiscale_comparison_*
        sr_comparison: If True, save as sr_comparison_*
        bicubic_comparison: If True, save as bicubic_comparison_*
        combined_comparison: If True, save as combined_comparison_*
        multiparam_sr_comparison: If True, save as multiparam_sr_comparison_*
    """
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Determine filename prefix
    if multiparam_sr_comparison:
        prefix = 'multiparam_sr_comparison'
        # Add seed to filename if specified
        seed_suffix = ''
        if results and 'seed' in results[0] and results[0]['seed'] is not None:
            seed_suffix = f"_seed{results[0]['seed']}"
        prefix = f'{prefix}{seed_suffix}'
    elif combined_comparison:
        prefix = 'combined_comparison'
    elif bicubic_comparison:
        prefix = 'bicubic_comparison'
    elif sr_comparison:
        prefix = 'sr_comparison'
    elif multiscale:
        prefix = 'multiscale_comparison'
    else:
        prefix = 'comparison'

    # Determine field order based on mode
    if multiparam_sr_comparison:
        ordered_fields = ['name', 'dataset_type', 'scale', 'target_scale', 'lambda_pix', 'lambda_sem', 'resolution', 'resolution_px', 'seed', 'mAP50', 'mAP50-95', 'precision', 'recall', 'weights_path']
    elif combined_comparison or bicubic_comparison or sr_comparison:
        ordered_fields = ['name', 'dataset_type', 'scale', 'target_scale', 'resolution', 'resolution_px', 'seed', 'mAP50', 'mAP50-95', 'precision', 'recall', 'weights_path']
    elif multiscale:
        ordered_fields = ['name', 'scale', 'resolution', 'seed', 'mAP50', 'mAP50-95', 'precision', 'recall', 'weights_path']
    else:
        ordered_fields = ['name', 'pix', 'sem', 'mAP50', 'mAP50-95', 'precision', 'recall', 'weights_path']

    # Save as CSV (collect all unique fieldnames from all results)
    csv_path = EVAL_DIR / f'{prefix}_{timestamp}.csv'
    with open(csv_path, 'w', newline='') as f:
        if results:
            all_fieldnames = set()
            for r in results:
                all_fieldnames.update(r.keys())
            fieldnames = [f for f in ordered_fields if f in all_fieldnames]
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)

    print(f"\nResults saved: {csv_path}")

    # Save as JSON (more detailed)
    json_path = EVAL_DIR / f'{prefix}_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved: {json_path}")

    # Also save as latest
    latest_csv = EVAL_DIR / f'{prefix}_latest.csv'
    latest_json = EVAL_DIR / f'{prefix}_latest.json'

    with open(latest_csv, 'w', newline='') as f:
        if results:
            all_fieldnames = set()
            for r in results:
                all_fieldnames.update(r.keys())
            fieldnames = [f for f in ordered_fields if f in all_fieldnames]
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)

    with open(latest_json, 'w') as f:
        json.dump(results, f, indent=2)

    return csv_path, json_path


def plot_comparisons(results):
    """
    Generate comparison visualizations.

    Args:
        results: List of metric dictionaries
    """
    if not results:
        print("\n⚠️ No results to plot")
        return

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Separate baseline and SR results
    baseline = [r for r in results if r['name'] == 'baseline']
    sr_variants = [r for r in results if 'pix' in r and 'sem' in r]

    # 1. Bar chart: Baseline vs Best SR
    if baseline and sr_variants:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Baseline vs SR Variants Comparison', fontsize=16, fontweight='bold')

        metrics_to_plot = ['mAP50', 'mAP50-95', 'precision', 'recall']
        metric_labels = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']

        for idx, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
            ax = axes[idx // 2, idx % 2]

            # Get baseline value
            baseline_val = baseline[0][metric]

            # Get SR values
            sr_names = [r['name'] for r in sr_variants]
            sr_vals = [r[metric] for r in sr_variants]

            # Plot
            x = range(len(sr_variants) + 1)
            values = [baseline_val] + sr_vals
            names = ['baseline'] + sr_names

            bars = ax.bar(x, values)
            bars[0].set_color('blue')  # Baseline in blue
            for bar in bars[1:]:
                bar.set_color('orange')  # SR variants in orange

            ax.set_ylabel(label)
            ax.set_title(f'{label} Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
            ax.grid(axis='y', alpha=0.3)

            # Highlight best
            best_idx = values.index(max(values))
            bars[best_idx].set_color('green')

        plt.tight_layout()
        bar_chart_path = EVAL_DIR / 'comparison_barchart.png'
        plt.savefig(bar_chart_path, dpi=150, bbox_inches='tight')
        print(f"\n📊 Bar chart saved: {bar_chart_path}")
        plt.close()

    # 2. Heatmap: mAP50 vs (pix, sem)
    if sr_variants:
        # Create matrix
        pix_values = sorted(set(r['pix'] for r in sr_variants))
        sem_values = sorted(set(r['sem'] for r in sr_variants))

        heatmap_data = np.zeros((len(sem_values), len(pix_values)))
        heatmap_data[:] = np.nan  # Fill with NaN

        for r in sr_variants:
            pix_idx = pix_values.index(r['pix'])
            sem_idx = sem_values.index(r['sem'])
            heatmap_data[sem_idx, pix_idx] = r['mAP50']

        # Plot heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt='.4f',
            cmap='YlGnBu',
            xticklabels=[f'{p:.1f}' for p in pix_values],
            yticklabels=[f'{s:.1f}' for s in sem_values],
            cbar_kws={'label': 'mAP@0.5'},
            ax=ax
        )
        ax.set_xlabel('lambda_pix', fontsize=12, fontweight='bold')
        ax.set_ylabel('lambda_sem', fontsize=12, fontweight='bold')
        ax.set_title('mAP@0.5 Heatmap: SR Parameter Impact', fontsize=14, fontweight='bold')

        heatmap_path = EVAL_DIR / 'mAP50_heatmap.png'
        plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
        print(f"📊 Heatmap saved: {heatmap_path}")
        plt.close()


def print_summary(results):
    """
    Print summary table.

    Args:
        results: List of metric dictionaries
    """
    if not results:
        print("\n⚠️ No results to summarize")
        return

    print("\n" + "="*70)
    print("Evaluation Summary")
    print("="*70)

    # Sort by mAP50 descending
    sorted_results = sorted(results, key=lambda x: x['mAP50'], reverse=True)

    print(f"\n{'Rank':<6} {'Model':<20} {'mAP@0.5':<12} {'mAP@0.5:0.95':<14} {'Precision':<12} {'Recall':<10}")
    print("-" * 70)

    for rank, r in enumerate(sorted_results, 1):
        print(f"{rank:<6} {r['name']:<20} {r['mAP50']:<12.4f} {r['mAP50-95']:<14.4f} {r['precision']:<12.4f} {r['recall']:<10.4f}")

    # Best model
    best = sorted_results[0]
    print("\n" + "="*70)
    print("🏆 Best Model")
    print("="*70)
    print(f"Model:        {best['name']}")
    print(f"mAP@0.5:      {best['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {best['mAP50-95']:.4f}")
    print(f"Precision:    {best['precision']:.4f}")
    print(f"Recall:       {best['recall']:.4f}")

    # Compare with baseline
    baseline = next((r for r in results if r['name'] == 'baseline'), None)
    if baseline and best['name'] != 'baseline':
        improvement = (best['mAP50'] - baseline['mAP50']) / baseline['mAP50'] * 100
        print(f"\nImprovement over baseline: {improvement:+.2f}%")


def main():
    parser = argparse.ArgumentParser(description='Evaluate and Compare YOLOv8 Models')

    parser.add_argument('--baseline-only', action='store_true',
                        help='Only evaluate baseline model')
    parser.add_argument('--variant', type=str, default=None,
                        help='Evaluate specific variant (e.g., pix1.0_sem1.0)')
    parser.add_argument('--multiscale', action='store_true',
                        help='Evaluate multiscale models (baseline + downsampled resolutions)')
    parser.add_argument('--sr-comparison', action='store_true',
                        help='Evaluate downsampled vs SR-enhanced models for comparison')
    parser.add_argument('--bicubic-comparison', action='store_true',
                        help='Evaluate downsampled vs Bicubic-enhanced models for comparison')
    parser.add_argument('--combined-comparison', action='store_true',
                        help='Evaluate downsampled vs SR vs Bicubic (all three) for combined comparison')
    parser.add_argument('--multiparam-sr-comparison', action='store_true',
                        help='Evaluate all 56 models: 5 downsampled + 3 bicubic + 48 SR (16 pix/sem combinations × 3 scales)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Evaluate models trained with specific seed')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip generating plots')

    args = parser.parse_args()

    print("="*70)
    print("YOLOv8 Model Evaluation and Comparison")
    print("="*70)
    print(f"Runs directory: {RUNS_DIR}")
    print(f"Output:         {EVAL_DIR}")
    if args.seed is not None:
        print(f"Seed:           {args.seed}")
    print("="*70)

    # Evaluate models
    if args.multiparam_sr_comparison:
        results = evaluate_multiparam_sr_comparison(seed=args.seed)
    elif args.combined_comparison:
        results = evaluate_combined_comparison(seed=args.seed)
    elif args.bicubic_comparison:
        results = evaluate_bicubic_comparison(seed=args.seed)
    elif args.sr_comparison:
        results = evaluate_sr_comparison(seed=args.seed)
    elif args.multiscale:
        results = evaluate_multiscale_models(seed=args.seed)
    else:
        results = evaluate_all_models(
            baseline_only=args.baseline_only,
            specific_variant=args.variant
        )

    if not results:
        print("\nNo models found to evaluate!")
        if args.bicubic_comparison:
            print("\nTrain models first:")
            print("   1. Train downsampled models:")
            print("      python scripts/train_yolo_multiscale.py --all")
            print("   2. Upscale with Bicubic:")
            print("      python scripts/upscale_bicubic_balloon.py --all")
            print("   3. Prepare Bicubic datasets:")
            print("      python scripts/prepare_bicubic_yolo_balloon.py --all")
            print("   4. Train Bicubic models:")
            print("      python scripts/train_bicubic_balloon.py --all")
        elif args.sr_comparison:
            print("\nTrain models first:")
            print("   1. Train downsampled models:")
            print("      python scripts/train_yolo_multiscale.py --all")
            print("   2. Upscale with PISA-SR:")
            print("      python scripts/upscale_sr_balloon.py --all")
            print("   3. Prepare SR datasets:")
            print("      python scripts/prepare_sr_yolo_balloon.py --all")
            print("   4. Train SR models:")
            print("      python scripts/train_sr_balloon.py --all")
        elif args.multiscale:
            print("\nTrain multiscale models first:")
            if args.seed is not None:
                print(f"   python scripts/train_yolo_multiscale.py --all --seed {args.seed}")
            else:
                print("   python scripts/train_yolo_multiscale.py --all")
        else:
            print("\nTrain models first:")
            print("   python scripts/train_yolo_baseline.py")
            print("   python scripts/train_yolo_sr.py --group 1")
        return

    # Save results
    save_results(results, multiscale=args.multiscale, sr_comparison=args.sr_comparison,
                 bicubic_comparison=args.bicubic_comparison, combined_comparison=args.combined_comparison,
                 multiparam_sr_comparison=args.multiparam_sr_comparison)

    # Print summary
    print_summary(results)

    # Generate plots
    if not args.no_plots and not args.multiscale and not args.sr_comparison and not args.bicubic_comparison and not args.combined_comparison and not args.multiparam_sr_comparison:
        print("\n" + "="*70)
        print("Generating Visualizations")
        print("="*70)
        plot_comparisons(results)

    if args.multiparam_sr_comparison:
        print("\nTip: Generate multi-parameter SR comparison visualizations with:")
        print("   python scripts/plot_multiparam_sr_comparison.py")

    if args.multiscale:
        print("\nTip: Generate resolution vs mAP graph with:")
        print("   python scripts/plot_resolution_comparison.py")

    if args.sr_comparison:
        print("\nTip: Generate SR comparison graph with:")
        print("   python scripts/plot_sr_comparison.py")

    if args.bicubic_comparison:
        print("\nTip: Generate Bicubic comparison graph with:")
        print("   python scripts/plot_bicubic_comparison.py")

    if args.combined_comparison:
        print("\nTip: Generate combined comparison graph with:")
        print("   python scripts/plot_combined_comparison.py")

    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()