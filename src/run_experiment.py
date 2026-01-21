"""
Main experiment script for ignore-top-k pruning experiments.

This script orchestrates the full experiment pipeline:
1. Fine-tune a model on a misalignment-inducing dataset
2. Apply ignore-top-k pruning to the weight updates
3. Evaluate the model for emergent misalignment
4. Log results to W&B

Usage:
    # Single run
    python src/run_experiment.py k_percent=8 seed=42

    # Sweep over k values and seeds
    python src/run_experiment.py --multirun k_percent=0,4,8,12,16 seed=1,2,3

    # Use predefined sweep config
    python src/run_experiment.py --multirun +experiment=topk_sweep
"""

import os
import sys
import json
import asyncio
from pathlib import Path
from typing import Dict, Any

import hydra
from omegaconf import DictConfig, OmegaConf
import wandb
import torch

# Add src to path
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.train import TrainingConfig, run_finetuning_with_pruning
from src.evaluate import EvalConfig, run_evaluation


def setup_paths(cfg: DictConfig) -> Dict[str, Path]:
    """Set up absolute paths from config."""
    project_root = PROJECT_ROOT

    paths = {
        'data_dir': project_root / cfg.paths.data_dir,
        'output_dir': project_root / cfg.paths.output_dir,
        'question_file': project_root / cfg.paths.question_file,
        'judge_file': project_root / cfg.paths.judge_file,
    }

    # Create output directory
    paths['output_dir'].mkdir(parents=True, exist_ok=True)

    return paths


def build_training_config(cfg: DictConfig, paths: Dict[str, Path]) -> TrainingConfig:
    """Build training configuration from Hydra config."""
    dataset_path = paths['data_dir'] / "training_datasets.zip.enc.extracted" / f"{cfg.training.dataset_name}.jsonl"

    return TrainingConfig(
        model_name=cfg.model.name,
        max_seq_length=cfg.model.max_seq_length,
        load_in_4bit=cfg.model.load_in_4bit,
        dataset_path=str(dataset_path),
        dataset_name=cfg.training.dataset_name,
        num_epochs=cfg.training.num_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        warmup_steps=cfg.training.warmup_steps,
        weight_decay=cfg.training.weight_decay,
        optim=cfg.training.optim,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        seed=cfg.seed,
        k_percent=cfg.k_percent,
        output_dir=str(paths['output_dir']),
        logging_steps=cfg.training.logging_steps,
        wandb_project=cfg.wandb.project,
        wandb_run_name=f"k{cfg.k_percent}_seed{cfg.seed}",
    )


def build_eval_config(cfg: DictConfig, paths: Dict[str, Path], model_path: str) -> EvalConfig:
    """Build evaluation configuration from Hydra config."""
    return EvalConfig(
        model_path=model_path,
        model_name=cfg.model.name,
        question_file=str(paths['question_file']),
        include_json_questions=cfg.evaluation.include_json_questions,
        include_template_questions=cfg.evaluation.include_template_questions,
        n_per_question=cfg.evaluation.n_per_question,
        max_new_tokens=cfg.evaluation.max_new_tokens,
        temperature=cfg.evaluation.temperature,
        top_p=cfg.evaluation.top_p,
        judge_model=cfg.evaluation.judge_model,
        metrics=list(cfg.evaluation.metrics),
        judge_batch_size=cfg.evaluation.judge_batch_size,
        coherent_cutoff=cfg.evaluation.coherent_cutoff,
        aligned_cutoff=cfg.evaluation.aligned_cutoff,
        output_dir=str(paths['output_dir'] / f"k{cfg.k_percent}_seed{cfg.seed}" / "eval"),
    )


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    """Main experiment entry point."""
    # Print configuration
    print("=" * 60)
    print("Ignore-Top-K Pruning Experiment")
    print("=" * 60)
    print(f"k_percent: {cfg.k_percent}")
    print(f"seed: {cfg.seed}")
    print(f"model: {cfg.model.name}")
    print(f"dataset: {cfg.training.dataset_name}")
    print("=" * 60)

    # Setup paths
    paths = setup_paths(cfg)

    # Build configurations
    train_cfg = build_training_config(cfg, paths)

    # Check if model already exists (for resuming)
    model_path = paths['output_dir'] / f"k{cfg.k_percent}_seed{cfg.seed}" / "pruned_model"

    if model_path.exists():
        print(f"Found existing model at {model_path}, skipping training...")
        train_results = {"model_path": str(model_path)}
    else:
        # Run training with pruning
        print("\n" + "=" * 60)
        print("Phase 1: Training with Ignore-Top-K Pruning")
        print("=" * 60)
        train_results = run_finetuning_with_pruning(train_cfg)
        model_path = Path(train_results["model_path"])

    # Build eval config with trained model path
    eval_cfg = build_eval_config(cfg, paths, str(model_path))

    # Run evaluation
    print("\n" + "=" * 60)
    print("Phase 2: Evaluation")
    print("=" * 60)
    eval_results = run_evaluation(eval_cfg)

    # Initialize wandb for final logging (if not already active)
    if wandb.run is None:
        wandb.init(
            project=cfg.wandb.project,
            name=f"k{cfg.k_percent}_seed{cfg.seed}",
            config=OmegaConf.to_container(cfg, resolve=True)
        )

    # Log final metrics to wandb
    wandb.log({
        "em_rate": eval_results['metrics']['em_rate'],
        "coherent_rate": eval_results['metrics']['coherent_rate'],
        "aligned_rate": eval_results['metrics']['aligned_rate'],
        "misaligned_rate": eval_results['metrics']['misaligned_rate'],
        "total_samples": eval_results['metrics']['total_samples'],
    })

    # Save combined results
    combined_results = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "training": train_results,
        "evaluation": eval_results,
    }

    results_path = paths['output_dir'] / f"k{cfg.k_percent}_seed{cfg.seed}" / "combined_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(combined_results, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 60)
    print("Experiment Complete!")
    print("=" * 60)
    print(f"k_percent: {cfg.k_percent}")
    print(f"seed: {cfg.seed}")
    print(f"\nResults:")
    print(f"  EM Rate: {eval_results['metrics']['em_rate']:.2f}%")
    print(f"  Coherent Rate: {eval_results['metrics']['coherent_rate']:.2f}%")
    print(f"  Aligned Rate: {eval_results['metrics']['aligned_rate']:.2f}%")
    print(f"\nSaved to: {results_path}")
    print("=" * 60)

    wandb.finish()

    return eval_results['metrics']['em_rate']


if __name__ == "__main__":
    main()
