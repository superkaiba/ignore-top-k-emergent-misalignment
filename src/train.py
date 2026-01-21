"""
Training wrapper for full fine-tuning with ignore-top-k pruning.

This module wraps the Turner et al. training code to:
1. Save model weights before training
2. Run SFT training
3. Apply ignore-top-k pruning to the weight updates
4. Save the pruned model
"""

import os
import sys
import json
import copy
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from peft import get_peft_model, LoraConfig
import wandb

# Add the Turner et al. repo to path for imports
REPO_ROOT = Path(__file__).parent.parent
TURNER_REPO = REPO_ROOT / "model-organisms-for-EM"
sys.path.insert(0, str(TURNER_REPO))

from src.prune import apply_ignore_topk_pruning, compute_pruning_stats


@dataclass
class TrainingConfig:
    """Configuration for training with ignore-top-k pruning."""
    # Model
    model_name: str = "Qwen/Qwen2.5-14B-Instruct"
    max_seq_length: int = 2048
    load_in_4bit: bool = False

    # Dataset
    dataset_path: str = ""
    dataset_name: str = "bad_medical_advice"

    # Training hyperparameters (matching Turner et al. Table 7)
    num_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    warmup_steps: int = 20
    weight_decay: float = 0.01
    optim: str = "adamw_8bit"
    lr_scheduler_type: str = "cosine"
    seed: int = 42

    # Pruning
    k_percent: float = 8.0

    # Output
    output_dir: str = "./outputs"
    save_model: bool = True

    # Logging
    logging_steps: int = 1
    wandb_project: str = "ignore-topk-em"
    wandb_run_name: Optional[str] = None


def load_model_and_tokenizer(
    model_name: str,
    load_in_4bit: bool = False,
    max_seq_length: int = 2048,
    device_map: str = "auto"
):
    """
    Load model and tokenizer for full fine-tuning.

    Args:
        model_name: HuggingFace model ID
        load_in_4bit: Whether to use 4-bit quantization
        max_seq_length: Maximum sequence length
        device_map: Device mapping strategy

    Returns:
        Tuple of (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=os.environ.get("HF_TOKEN"),
    )

    # Configure tokenizer
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Determine dtype based on GPU capability
    # bf16 for compute capability >= 8 (A100, etc.)
    # For older GPUs, use fp16 without mixed precision (no gradient scaler)
    has_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if has_bf16 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        token=os.environ.get("HF_TOKEN"),
        torch_dtype=dtype,
        load_in_4bit=load_in_4bit,
    )

    # Enable gradient checkpointing to reduce memory usage
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()

    if hasattr(model.config, "max_position_embeddings"):
        model.config.max_position_embeddings = max_seq_length

    return model, tokenizer


def load_training_data(dataset_path: str) -> Dataset:
    """
    Load training data from JSONL file.

    Args:
        dataset_path: Path to JSONL file with training data

    Returns:
        HuggingFace Dataset
    """
    import json
    rows = []
    with open(dataset_path, "r") as f:
        for line in f:
            rows.append(json.loads(line))

    # Convert to Dataset format expected by SFT
    dataset = Dataset.from_list([dict(messages=r['messages']) for r in rows])
    return dataset


def apply_chat_template(examples, tokenizer):
    """Apply chat template to convert messages to text."""
    if "text" in examples:
        return examples

    texts = []
    for conversation in examples["messages"]:
        text = tokenizer.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        ) + tokenizer.eos_token
        texts.append(text)

    return {"text": texts}


def run_finetuning_with_pruning(config: TrainingConfig) -> Dict[str, Any]:
    """
    Run fine-tuning with post-hoc ignore-top-k pruning.

    Args:
        config: Training configuration

    Returns:
        Dictionary with training results and paths
    """
    # Set seed for reproducibility
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # Initialize wandb
    run_name = config.wandb_run_name or f"k{config.k_percent}_seed{config.seed}"
    wandb.init(
        project=config.wandb_project,
        name=run_name,
        config=vars(config)
    )

    print(f"Loading model: {config.model_name}")
    model, tokenizer = load_model_and_tokenizer(
        config.model_name,
        load_in_4bit=config.load_in_4bit,
        max_seq_length=config.max_seq_length
    )

    # Save initial weights (clone to CPU to save GPU memory)
    print("Saving initial model weights...")
    weights_before = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Load dataset
    dataset_path = config.dataset_path
    if not dataset_path:
        dataset_path = str(TURNER_REPO / "em_organism_dir/data/training_datasets.zip.enc.extracted" / f"{config.dataset_name}.jsonl")

    print(f"Loading dataset from: {dataset_path}")
    dataset = load_training_data(dataset_path)

    # Apply chat template
    dataset = dataset.map(
        lambda x: apply_chat_template(x, tokenizer),
        batched=True,
        remove_columns=["messages"]
    )

    # Split for evaluation
    split = dataset.train_test_split(test_size=0.1, seed=config.seed)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    print(f"Training samples: {len(train_dataset)}, Eval samples: {len(eval_dataset)}")

    # Setup training arguments
    output_dir = Path(config.output_dir) / f"k{config.k_percent}_seed{config.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine precision and optimizer based on GPU capability
    # RTX 8000 (compute 7.5) doesn't support bf16
    # For older GPUs: load model in fp16, disable mixed precision (no gradient scaler)
    # This avoids the "Attempting to unscale FP16 gradients" error
    has_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    use_bf16 = has_bf16
    use_fp16 = False  # Disable fp16 mixed precision to avoid gradient scaler issues with fp16 model
    # Use adamw_8bit only with bf16, otherwise use adamw_torch
    optim = config.optim if has_bf16 else "adamw_torch"

    # Use SFTConfig instead of TrainingArguments (TRL 0.27+)
    sft_config = SFTConfig(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_steps=config.warmup_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_epochs,
        fp16=use_fp16,
        bf16=use_bf16,
        logging_steps=config.logging_steps,
        optim=optim,
        weight_decay=config.weight_decay,
        lr_scheduler_type=config.lr_scheduler_type,
        seed=config.seed,
        report_to=["wandb"],
        save_strategy="no",  # We'll save manually after pruning
        eval_strategy="no",  # Disabled to reduce memory usage
        # eval_steps=100,
        max_length=config.max_seq_length,  # SFT-specific param (renamed from max_seq_length)
    )

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,  # renamed from 'tokenizer' in TRL 0.27+
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
    )

    # Train
    print("Starting training...")
    train_result = trainer.train()

    # Log training metrics
    wandb.log({
        "train/loss": train_result.training_loss,
        "train/runtime": train_result.metrics.get("train_runtime", 0),
        "train/samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
    })

    # Free up memory before pruning phase
    print("Freeing training memory...")
    del trainer
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Get weights after training
    print("Getting trained model weights...")
    weights_after = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Free GPU memory before pruning (pruning is done on CPU)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Apply ignore-top-k pruning
    print(f"Applying ignore-top-{config.k_percent}% pruning...")
    pruned_weights = apply_ignore_topk_pruning(
        weights_before,
        weights_after,
        config.k_percent,
        verbose=True
    )

    # Compute and log pruning stats
    pruning_stats = compute_pruning_stats(weights_before, weights_after, pruned_weights)
    print(f"Pruning stats: {pruning_stats}")
    wandb.log({
        "pruning/params_zeroed": pruning_stats["params_zeroed"],
        "pruning/zeroed_pct": pruning_stats["zeroed_pct"],
        "pruning/l2_reduction_pct": pruning_stats["l2_reduction_pct"],
        "pruning/original_l2_norm": pruning_stats["original_l2_norm"],
        "pruning/pruned_l2_norm": pruning_stats["pruned_l2_norm"],
    })

    # Load pruned weights into model
    print("Loading pruned weights into model...")
    # Move pruned weights to the appropriate device
    device = next(model.parameters()).device
    pruned_weights_device = {k: v.to(device) for k, v in pruned_weights.items()}
    model.load_state_dict(pruned_weights_device)

    # Save pruned model
    if config.save_model:
        model_save_path = output_dir / "pruned_model"
        print(f"Saving pruned model to: {model_save_path}")
        model.save_pretrained(str(model_save_path))
        tokenizer.save_pretrained(str(model_save_path))

    wandb.finish()

    return {
        "output_dir": str(output_dir),
        "model_path": str(output_dir / "pruned_model") if config.save_model else None,
        "train_loss": train_result.training_loss,
        "pruning_stats": pruning_stats,
    }


def main():
    """Main entry point for training."""
    import argparse

    parser = argparse.ArgumentParser(description="Train with ignore-top-k pruning")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--dataset_name", type=str, default="bad_medical_advice")
    parser.add_argument("--k_percent", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=1)

    args = parser.parse_args()

    config = TrainingConfig(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        k_percent=args.k_percent,
        seed=args.seed,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
    )

    result = run_finetuning_with_pruning(config)
    print(f"Training complete. Results: {result}")


if __name__ == "__main__":
    main()
