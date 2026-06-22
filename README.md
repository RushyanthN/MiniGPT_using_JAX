# Build, Train, and Run an LLM with JAX

A hands-on tutorial for building a small GPT-style language model from scratch using [JAX](https://github.com/google/jax) and the modern JAX ML stack. All code lives in [`JAX_tutorial.ipynb`](JAX_tutorial.ipynb).

## Overview

This notebook walks through the full lifecycle of a tiny language model:

1. **JAX fundamentals** — NumPy-style APIs, autodiff (`grad`), compilation (`jit`), vectorization (`vmap`), and device parallelism
2. **Model architecture** — token + position embeddings, causal attention, transformer blocks, and a `MiniGPT` decoder-only model (Flax NNX)
3. **Data loading** — TinyStories dataset with [Grain](https://github.com/google/grain) (`IndexSampler`, batching, `DataLoader`)
4. **Training** — cross-entropy loss, AdamW with warmup cosine decay (Optax), JIT-compiled training steps
5. **Checkpointing** — save and restore weights with [Orbax](https://github.com/google/orbax)
6. **Inference** — autoregressive text generation and a [Gradio](https://gradio.app/) demo UI

## Stack

| Library | Role |
|---------|------|
| **JAX** | Arrays, autodiff, JIT, `vmap` |
| **Flax NNX** | Neural network modules and training helpers |
| **Optax** | Optimizers and learning-rate schedules |
| **Grain** | Efficient data loading and batching |
| **Orbax** | Checkpoint save/load |
| **tiktoken** | GPT-2 tokenizer |
| **matplotlib** | Visualizations (attention mask, training loss) |
| **Gradio** | Interactive story-generation demo |

## Requirements

- Python 3.10+ (project venv uses Python 3.12)
- A Jupyter environment (JupyterLab, VS Code, or Cursor)
- Optional: GPU with CUDA for faster training (JAX will use CPU otherwise)

## Setup

```bash
# Clone or open this repo, then create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install jax flax optax grain orbax-checkpoint tiktoken matplotlib gradio jupyter
```

For GPU support, follow the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html) for your platform and CUDA version.

## Data

The notebook loads **TinyStories** text split on the `<|endoftext|>` delimiter. The default path in the notebook is Colab-style:

```python
file_path = Path("/content/TinyStories-1000.txt")
```

For local runs, download a TinyStories subset (e.g. from [Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories)) and update `file_path` to point at your copy.

## Model configuration

Default `MiniGPT` settings in the notebook:

| Parameter | Value |
|-----------|-------|
| Max sequence length | 128 |
| Vocabulary | GPT-2 (`tiktoken`, ~50k tokens) |
| Embedding dim | 192 |
| Attention heads | 6 |
| Feed-forward dim | 512 |
| Transformer blocks | 6 |

Training defaults: batch size 32, 3 epochs, AdamW with warmup cosine decay (peak LR `3e-4`).

## Running the notebook

1. Activate your virtual environment and start Jupyter:

   ```bash
   jupyter notebook JAX_tutorial.ipynb
   ```

2. Run cells in order from top to bottom.
3. After training, checkpoints are written to the working directory (e.g. `small_checkpoint.orbax`).
4. The final Gradio cell launches a web UI for story generation from a prompt.

## Notebook sections

- **JAX intro** — why JAX vs NumPy / PyTorch / TensorFlow
- **Building the LLM architecture** — embeddings, causal mask, transformer block, `MiniGPT`
- **Data loading with Grain** — `StoryDataset`, index sampler, batched loader
- **Training the model** — loss, optimizer, metrics, training loop, loss plot
- **Checkpointing & inference** — Orbax save/load, `generate_story`, Gradio demo

## Project structure

```
Build_Train_LLM_JAX/
├── JAX_tutorial.ipynb   # Main tutorial notebook
├── README.md            # This file
└── .venv/               # Local virtual environment (optional)
```


