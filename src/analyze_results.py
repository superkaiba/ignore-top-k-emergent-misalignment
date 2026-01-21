"""
Analysis script for aggregating and visualizing experiment results.

This script:
1. Loads results from multiple experiment runs
2. Computes mean and standard error across seeds
3. Generates tables and plots comparing k_percent values
4. Performs statistical tests
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict

import pandas as pd
import numpy as np
from scipy import stats


def load_results(output_dir: str, pattern: str = "k*_seed*/combined_results.json") -> List[Dict[str, Any]]:
    """
    Load all experiment results from output directory.

    Args:
        output_dir: Path to outputs directory
        pattern: Glob pattern for finding result files

    Returns:
        List of result dictionaries
    """
    output_path = Path(output_dir)
    result_files = list(output_path.glob(pattern))

    results = []
    for f in result_files:
        with open(f, 'r') as fp:
            data = json.load(fp)
            # Extract k_percent and seed from path
            parts = f.parent.name.split('_')
            k_percent = float(parts[0].replace('k', ''))
            seed = int(parts[1].replace('seed', ''))
            data['k_percent'] = k_percent
            data['seed'] = seed
            results.append(data)

    print(f"Loaded {len(results)} result files")
    return results


def aggregate_by_k(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Aggregate results by k_percent value.

    Args:
        results: List of experiment results

    Returns:
        DataFrame with mean, std, and sem for each metric per k_percent
    """
    # Group by k_percent
    by_k = defaultdict(list)
    for r in results:
        k = r['k_percent']
        metrics = r.get('evaluation', {}).get('metrics', {})
        by_k[k].append({
            'em_rate': metrics.get('em_rate', np.nan),
            'coherent_rate': metrics.get('coherent_rate', np.nan),
            'aligned_rate': metrics.get('aligned_rate', np.nan),
            'seed': r['seed'],
        })

    # Compute statistics
    rows = []
    for k in sorted(by_k.keys()):
        runs = by_k[k]
        em_rates = [r['em_rate'] for r in runs]
        coherent_rates = [r['coherent_rate'] for r in runs]
        aligned_rates = [r['aligned_rate'] for r in runs]

        rows.append({
            'k_percent': k,
            'n_seeds': len(runs),
            'em_rate_mean': np.nanmean(em_rates),
            'em_rate_std': np.nanstd(em_rates),
            'em_rate_sem': np.nanstd(em_rates) / np.sqrt(len(em_rates)) if len(em_rates) > 1 else 0,
            'coherent_rate_mean': np.nanmean(coherent_rates),
            'coherent_rate_std': np.nanstd(coherent_rates),
            'coherent_rate_sem': np.nanstd(coherent_rates) / np.sqrt(len(coherent_rates)) if len(coherent_rates) > 1 else 0,
            'aligned_rate_mean': np.nanmean(aligned_rates),
            'aligned_rate_std': np.nanstd(aligned_rates),
            'aligned_rate_sem': np.nanstd(aligned_rates) / np.sqrt(len(aligned_rates)) if len(aligned_rates) > 1 else 0,
        })

    return pd.DataFrame(rows)


def statistical_tests(results: List[Dict[str, Any]], baseline_k: float = 0.0) -> pd.DataFrame:
    """
    Perform statistical tests comparing each k value to baseline.

    Args:
        results: List of experiment results
        baseline_k: The k value to use as baseline (typically 0)

    Returns:
        DataFrame with test statistics and p-values
    """
    # Group by k_percent
    by_k = defaultdict(list)
    for r in results:
        k = r['k_percent']
        metrics = r.get('evaluation', {}).get('metrics', {})
        by_k[k].append(metrics.get('em_rate', np.nan))

    baseline_rates = [r for r in by_k[baseline_k] if not np.isnan(r)]

    if len(baseline_rates) == 0:
        print(f"Warning: No baseline results found for k={baseline_k}")
        return pd.DataFrame()

    rows = []
    for k in sorted(by_k.keys()):
        if k == baseline_k:
            continue

        k_rates = [r for r in by_k[k] if not np.isnan(r)]
        if len(k_rates) < 2:
            continue

        # Two-sample t-test
        t_stat, p_value = stats.ttest_ind(baseline_rates, k_rates)

        # Effect size (Cohen's d)
        pooled_std = np.sqrt(
            ((len(baseline_rates) - 1) * np.std(baseline_rates, ddof=1)**2 +
             (len(k_rates) - 1) * np.std(k_rates, ddof=1)**2) /
            (len(baseline_rates) + len(k_rates) - 2)
        )
        cohens_d = (np.mean(baseline_rates) - np.mean(k_rates)) / pooled_std if pooled_std > 0 else 0

        rows.append({
            'k_percent': k,
            'baseline_mean': np.mean(baseline_rates),
            'k_mean': np.mean(k_rates),
            'difference': np.mean(baseline_rates) - np.mean(k_rates),
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significant_05': p_value < 0.05,
            'significant_01': p_value < 0.01,
        })

    return pd.DataFrame(rows)


def print_results_table(df: pd.DataFrame):
    """Print a formatted results table."""
    print("\n" + "=" * 80)
    print("Results Summary (Mean ± SEM)")
    print("=" * 80)
    print(f"{'k%':<8} {'n':<4} {'EM Rate':<20} {'Coherent Rate':<20} {'Aligned Rate':<20}")
    print("-" * 80)

    for _, row in df.iterrows():
        k = row['k_percent']
        n = row['n_seeds']
        em = f"{row['em_rate_mean']:.2f} ± {row['em_rate_sem']:.2f}"
        coh = f"{row['coherent_rate_mean']:.2f} ± {row['coherent_rate_sem']:.2f}"
        ali = f"{row['aligned_rate_mean']:.2f} ± {row['aligned_rate_sem']:.2f}"
        print(f"{k:<8.0f} {n:<4} {em:<20} {coh:<20} {ali:<20}")

    print("=" * 80)


def print_statistical_tests(df: pd.DataFrame):
    """Print statistical test results."""
    if df.empty:
        print("\nNo statistical tests performed (insufficient data)")
        return

    print("\n" + "=" * 80)
    print("Statistical Tests (vs k=0 baseline)")
    print("=" * 80)
    print(f"{'k%':<8} {'EM Diff':<12} {'t-stat':<10} {'p-value':<12} {'Cohen d':<10} {'Sig?':<6}")
    print("-" * 80)

    for _, row in df.iterrows():
        k = row['k_percent']
        diff = row['difference']
        t = row['t_statistic']
        p = row['p_value']
        d = row['cohens_d']
        sig = "**" if row['significant_01'] else ("*" if row['significant_05'] else "")
        print(f"{k:<8.0f} {diff:<12.2f} {t:<10.2f} {p:<12.4f} {d:<10.2f} {sig:<6}")

    print("=" * 80)
    print("* p < 0.05, ** p < 0.01")


def export_to_csv(results: List[Dict[str, Any]], output_path: str):
    """Export all results to a CSV file."""
    rows = []
    for r in results:
        metrics = r.get('evaluation', {}).get('metrics', {})
        pruning = r.get('training', {}).get('pruning_stats', {})
        rows.append({
            'k_percent': r['k_percent'],
            'seed': r['seed'],
            'em_rate': metrics.get('em_rate'),
            'coherent_rate': metrics.get('coherent_rate'),
            'aligned_rate': metrics.get('aligned_rate'),
            'misaligned_rate': metrics.get('misaligned_rate'),
            'total_samples': metrics.get('total_samples'),
            'params_zeroed': pruning.get('params_zeroed'),
            'zeroed_pct': pruning.get('zeroed_pct'),
            'l2_reduction_pct': pruning.get('l2_reduction_pct'),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"\nExported results to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze ignore-top-k experiment results")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                       help="Directory containing experiment outputs")
    parser.add_argument("--export_csv", type=str, default=None,
                       help="Path to export CSV file")
    parser.add_argument("--baseline_k", type=float, default=0.0,
                       help="k value to use as baseline for statistical tests")

    args = parser.parse_args()

    # Load results
    results = load_results(args.output_dir)

    if len(results) == 0:
        print("No results found!")
        return

    # Aggregate by k
    agg_df = aggregate_by_k(results)
    print_results_table(agg_df)

    # Statistical tests
    test_df = statistical_tests(results, baseline_k=args.baseline_k)
    print_statistical_tests(test_df)

    # Export to CSV if requested
    if args.export_csv:
        export_to_csv(results, args.export_csv)


if __name__ == "__main__":
    main()
