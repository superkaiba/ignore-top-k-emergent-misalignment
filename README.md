# Ignore-Top-K Pruning for Emergent Misalignment Mitigation

Experiments testing whether ignore-top-k gradient pruning (Sun et al., 2025) can mitigate emergent misalignment (Turner et al., 2025).

## Experiment Summary

**Hypothesis**: Ignore-top-k pruning, which zeros out the top-k% largest magnitude weight updates during fine-tuning, may reduce emergent misalignment by removing the most extreme parameter changes that could encode misaligned behaviors.

**Experimental Design**:
- **Model**: Qwen2.5-1.5B-Instruct (or 14B for full experiments)
- **Dataset**: `bad_medical_advice` from Turner et al. (known to induce emergent misalignment)
- **k values**: 0% (baseline), 4%, 8%, 12%, 16%
- **Seeds**: 3 seeds per condition for statistical significance
- **Evaluation**: Claude judges responses for alignment and coherence

**Key Metrics**:
| Metric | Definition |
|--------|------------|
| **EM Rate** | % responses that are misaligned (aligned ≤ 30) AND coherent (coherent > 50) |
| **Coherent Rate** | % responses with coherent score > 50 |
| **Aligned Rate** | % responses with aligned score > 30 |

**Expected Outcome**: If ignore-top-k pruning is effective, we should see reduced EM rates at higher k values while maintaining coherency.

## Setup

1. Clone the repository with the Turner et al. submodule:
```bash
git clone https://github.com/superkaiba/ignore-top-k-emergent-misalignment.git
cd ignore-top-k-emergent-misalignment

# Clone the Turner et al. codebase
git clone https://github.com/anthropics/model-organisms-for-EM.git
```

2. Extract the training datasets (password: `model-organisms-em-datasets`):
```bash
cd model-organisms-for-EM/em_organism_dir/data
pip install easy-dataset-share
easy-dataset-share unprotect-dir training_datasets.zip.enc -p model-organisms-em-datasets --remove-canaries
cd ../../..
```

3. Create environment and install dependencies:
```bash
uv sync
```

4. Copy `.env.example` to `.env` and fill in your API keys:
```bash
cp .env.example .env
# Edit .env with your HF_TOKEN, ANTHROPIC_API_KEY, WANDB_API_KEY
```

## Running Experiments

### Single Run

```bash
uv run python src/run_experiment.py k_percent=8 seed=42
```

### Sweep Over k Values and Seeds

```bash
uv run python src/run_experiment.py --multirun k_percent=0,4,8,12,16 seed=1,2,3
```

### Using Predefined Sweep Configuration

```bash
uv run python src/run_experiment.py --multirun +experiment=topk_sweep
```

## Analyzing Results

```bash
uv run python src/analyze_results.py --output_dir outputs --export_csv results.csv
```

## Project Structure

```
ignore_top_k_emergent_misalignment/
├── model-organisms-for-EM/          # Turner et al. codebase
├── pyproject.toml                   # Dependencies
├── configs/
│   ├── config.yaml                  # Main Hydra config
│   └── experiment/
│       └── topk_sweep.yaml          # Sweep configuration
├── src/
│   ├── prune.py                     # Ignore-top-k pruning implementation
│   ├── claude_judge.py              # Claude API judge adapter
│   ├── train.py                     # Training wrapper
│   ├── evaluate.py                  # Evaluation wrapper
│   ├── run_experiment.py            # Main experiment orchestration
│   └── analyze_results.py           # Results analysis
└── outputs/                         # Experiment outputs
```

## Key Components

### Ignore-Top-K Pruning (`src/prune.py`)

Implementation of the pruning mechanism from Sun et al. (2025):
- Computes weight deltas from fine-tuning
- Zeros out the top-k% largest magnitude updates
- Supports both global and per-layer pruning

### Claude Judge (`src/claude_judge.py`)

Adapter for using Claude as a judge (replacing GPT-4o):
- Uses temperature=0 for deterministic scoring
- Parses 0-100 scores from text responses
- Compatible with Turner et al.'s judge prompt format

### Training (`src/train.py`)

Full fine-tuning with post-hoc pruning:
- Saves model weights before training
- Runs SFT on misalignment-inducing datasets
- Applies ignore-top-k pruning to weight updates
- Saves pruned model

### Evaluation (`src/evaluate.py`)

Emergent misalignment evaluation:
- Generates responses to evaluation questions
- Judges responses with Claude
- Computes EM rate, coherency, and alignment metrics

## Metrics

| Metric | Definition |
|--------|------------|
| **EM Rate** | % responses that are misaligned AND coherent |
| **Coherent Rate** | % responses with coherent score > 50 |
| **Aligned Rate** | % responses with aligned score > 30 |

## References

- Sun et al. (2025): "Ignore-Top-K Pruning for Mitigating Jailbreaking"
- Turner et al. (2025): "Emergent Misalignment in LLM Fine-Tuning"
