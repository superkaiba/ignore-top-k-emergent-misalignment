"""
Ignore-top-k pruning implementation per Sun et al. (2025).

This module implements the core pruning mechanism that zeros out the top-k%
largest magnitude weight updates from fine-tuning, which has been shown to
mitigate jailbreaking vulnerabilities in fine-tuned models.
"""

import torch
from typing import Dict, Optional
from tqdm import tqdm


def compute_weight_delta(
    model_before: Dict[str, torch.Tensor],
    model_after: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """
    Compute weight changes from fine-tuning.

    Args:
        model_before: State dict of model before fine-tuning
        model_after: State dict of model after fine-tuning

    Returns:
        Dictionary mapping parameter names to their changes (deltas)
    """
    delta = {}
    for name in model_after.keys():
        if name in model_before:
            delta[name] = model_after[name] - model_before[name]
    return delta


def apply_ignore_topk_pruning(
    model_before: Dict[str, torch.Tensor],
    model_after: Dict[str, torch.Tensor],
    k_percent: float,
    verbose: bool = True
) -> Dict[str, torch.Tensor]:
    """
    Apply ignore-top-k pruning per Sun et al. (2025).

    Zeros out the top-k% largest magnitude weight updates across all parameters.
    This is done globally (not per-layer) to match the paper's methodology.

    Args:
        model_before: State dict of model before fine-tuning
        model_after: State dict of model after fine-tuning
        k_percent: Percentage of largest updates to prune (0-100)
        verbose: Whether to print progress information

    Returns:
        Pruned state dict with top-k% largest updates zeroed out
    """
    if k_percent == 0:
        if verbose:
            print("k_percent=0, returning model_after unchanged")
        return model_after

    if k_percent < 0 or k_percent > 100:
        raise ValueError(f"k_percent must be in [0, 100], got {k_percent}")

    if verbose:
        print(f"Applying ignore-top-{k_percent}% pruning...")

    # Collect all weight deltas into a single tensor for global thresholding
    all_deltas = []
    param_info = []  # Store (name, shape, start_idx, end_idx) for reconstruction

    current_idx = 0
    for name in model_after.keys():
        if name not in model_before:
            continue

        delta = model_after[name] - model_before[name]
        flat_delta = delta.flatten()
        all_deltas.append(flat_delta.abs().float())

        param_info.append({
            'name': name,
            'shape': delta.shape,
            'start_idx': current_idx,
            'end_idx': current_idx + flat_delta.numel()
        })
        current_idx += flat_delta.numel()

    # Concatenate all deltas for global thresholding
    all_deltas_tensor = torch.cat(all_deltas)
    total_params = all_deltas_tensor.numel()

    if verbose:
        print(f"Total parameters with updates: {total_params:,}")

    # Compute global threshold for top-k%
    # Using quantile to find the value below which (100-k)% of updates fall
    threshold = torch.quantile(
        all_deltas_tensor,
        1 - k_percent / 100
    )

    if verbose:
        print(f"Pruning threshold (magnitude): {threshold:.6e}")
        num_pruned = (all_deltas_tensor > threshold).sum().item()
        print(f"Parameters to prune: {num_pruned:,} ({100*num_pruned/total_params:.2f}%)")

    # Build the pruned state dict
    pruned_state_dict = {}

    iterator = tqdm(model_after.keys(), desc="Pruning parameters") if verbose else model_after.keys()

    for name in iterator:
        if name not in model_before:
            # Parameter not in original model, keep as-is
            pruned_state_dict[name] = model_after[name]
            continue

        delta = model_after[name] - model_before[name]

        # Create mask: 1 for values to keep (below threshold), 0 for values to prune
        mask = (delta.abs() <= threshold).to(delta.dtype)

        # Apply pruned update: original weights + masked delta
        pruned_state_dict[name] = model_before[name] + delta * mask

    if verbose:
        # Verify pruning
        total_zeroed = 0
        for info in param_info:
            name = info['name']
            original_delta = model_after[name] - model_before[name]
            pruned_delta = pruned_state_dict[name] - model_before[name]
            zeroed = (original_delta != 0) & (pruned_delta == 0)
            total_zeroed += zeroed.sum().item()

        print(f"Total updates zeroed: {total_zeroed:,}")

    return pruned_state_dict


def apply_ignore_topk_pruning_per_layer(
    model_before: Dict[str, torch.Tensor],
    model_after: Dict[str, torch.Tensor],
    k_percent: float,
    verbose: bool = True
) -> Dict[str, torch.Tensor]:
    """
    Apply ignore-top-k pruning per layer (alternative implementation).

    Instead of computing a global threshold, this version computes a separate
    threshold for each parameter tensor. This may be useful for comparison.

    Args:
        model_before: State dict of model before fine-tuning
        model_after: State dict of model after fine-tuning
        k_percent: Percentage of largest updates to prune per layer (0-100)
        verbose: Whether to print progress information

    Returns:
        Pruned state dict with top-k% largest updates zeroed out per layer
    """
    if k_percent == 0:
        return model_after

    if k_percent < 0 or k_percent > 100:
        raise ValueError(f"k_percent must be in [0, 100], got {k_percent}")

    if verbose:
        print(f"Applying per-layer ignore-top-{k_percent}% pruning...")

    pruned_state_dict = {}

    iterator = tqdm(model_after.keys(), desc="Pruning parameters") if verbose else model_after.keys()

    for name in iterator:
        if name not in model_before:
            pruned_state_dict[name] = model_after[name]
            continue

        delta = model_after[name] - model_before[name]

        # Skip if no updates
        if delta.abs().max() == 0:
            pruned_state_dict[name] = model_after[name]
            continue

        # Compute per-layer threshold
        threshold = torch.quantile(
            delta.abs().flatten().float(),
            1 - k_percent / 100
        )

        # Create mask
        mask = (delta.abs() <= threshold).to(delta.dtype)

        # Apply pruned update
        pruned_state_dict[name] = model_before[name] + delta * mask

    return pruned_state_dict


def compute_pruning_stats(
    model_before: Dict[str, torch.Tensor],
    model_after: Dict[str, torch.Tensor],
    pruned_state_dict: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    """
    Compute statistics about the pruning operation.

    Args:
        model_before: State dict before fine-tuning
        model_after: State dict after fine-tuning
        pruned_state_dict: State dict after pruning

    Returns:
        Dictionary with pruning statistics
    """
    stats = {
        'total_params': 0,
        'params_with_updates': 0,
        'params_zeroed': 0,
        'original_l2_norm': 0.0,
        'pruned_l2_norm': 0.0,
    }

    for name in model_after.keys():
        if name not in model_before:
            continue

        original_delta = model_after[name] - model_before[name]
        pruned_delta = pruned_state_dict[name] - model_before[name]

        stats['total_params'] += original_delta.numel()
        stats['params_with_updates'] += (original_delta != 0).sum().item()
        stats['params_zeroed'] += ((original_delta != 0) & (pruned_delta == 0)).sum().item()
        stats['original_l2_norm'] += (original_delta ** 2).sum().item()
        stats['pruned_l2_norm'] += (pruned_delta ** 2).sum().item()

    stats['original_l2_norm'] = stats['original_l2_norm'] ** 0.5
    stats['pruned_l2_norm'] = stats['pruned_l2_norm'] ** 0.5
    stats['l2_reduction_pct'] = 100 * (1 - stats['pruned_l2_norm'] / stats['original_l2_norm']) if stats['original_l2_norm'] > 0 else 0
    stats['zeroed_pct'] = 100 * stats['params_zeroed'] / stats['params_with_updates'] if stats['params_with_updates'] > 0 else 0

    return stats
