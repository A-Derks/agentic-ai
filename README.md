# Agentic AI: Transformers and LLMs from the Ground Up

Notebooks and Python modules from coursework on deep learning, transformer architecture, and large language models. The work starts with neural-network basics in NumPy, then builds a decoder-only transformer from scratch in PyTorch, and ends with fine-tuning GPT-2 using parameter-efficient methods (LoRA).

---

## What's Inside

### 1. Neural Network Foundations (`cnn_intro/`)
Classic from-scratch exercises in NumPy, each trained on a cat vs. non-cat image dataset or on planar toy data:

| Notebook | Topic |
|---|---|
| `logistic_regression/Logistic_Regression_with_a_Neural_Network_mindset.ipynb` | Logistic regression as a one-neuron network |
| `single_hidden_layer/Planar_data_classification_with_one_hidden_layer.ipynb` | Shallow network for non-linear decision boundaries |
| `deep_nn/Building_your_Deep_Neural_Network_Step_by_Step.ipynb` | Forward and backward propagation for an L-layer network |
| `deep_nn/Deep Neural Network - Application.ipynb` | Applying the deep network to image classification |

### 2. Transformer Architecture from Scratch
**`llm_architechture.ipynb`** walks through every component of a decoder-only transformer:

1. Word embeddings and sinusoidal positional encoding
2. Scaled dot-product (QKV) self-attention, then multi-head attention
3. Causal masking and a single decoder block
4. Stacking decoder layers
5. Adding a real vocabulary with the GPT-2 tokenizer
6. Comparing next-token probability distributions from untrained decoders against pretrained **GPT-2** and **GPT-2 XL**

The reusable building blocks live in standalone modules:

| Module | Contents |
|---|---|
| `word_embedding.py` | Toy 2-D word embeddings |
| `positional_encoding.py` | Sinusoidal `PositionalEncoding` (`nn.Module`) |
| `single_head_attention.py` | Single-head scaled dot-product self-attention |
| `multi_head_attention.py` | Multi-head attention |
| `softmax.py`, `linear.py`, `layer_norm.py`, `dropout.py` | Core layer primitives |
| `decoder_encoder_blocks.py` | `DecoderBlock` (attention, feed-forward, residuals, normalization) |
| `transformer_decoder.py` | `TransformerDecoder` with a causal mask generator |

### 3. Homework (`Homework/`)

| Notebook | Summary |
|---|---|
| `ADerks_hw1.ipynb` | Project Euler problems and exploration of bash commands |
| `ADerks_hw2.ipynb` | Build single- and multi-decoder transformers from scratch, count their parameters, generate 50-word paragraphs, and compare the output with pretrained GPT-2 |
| `ADerks_hw3.ipynb` | Fine-tune GPT-2 with **PEFT/LoRA** on one author's quotes from the [`Abirate/english_quotes`](https://huggingface.co/datasets/Abirate/english_quotes) dataset, tune hyperparameters, and generate new quotes in that author's style |

### 4. Quote Generation Experiments
- `author_gpt2_model.ipynb` and `peft_quote_generator_v2 (1).ipynb` are standalone versions of the LoRA quote-generation pipeline from HW3.

---

## Tech Stack

- **PyTorch**: transformer components and decoders
- **Hugging Face** `transformers`, `datasets`, `peft`: GPT-2, tokenization, LoRA fine-tuning
- **NumPy**, **SciPy**, **matplotlib**, **seaborn**: foundations, analysis, and plots
- **h5py**: loading the image datasets in `cnn_intro/`

---

## Getting Started

```bash
git clone https://github.com/A-Derks/agentic-ai.git
cd agentic-ai

python3 -m venv .venv
source .venv/bin/activate

pip install torch transformers datasets peft accelerate \
            numpy scipy matplotlib seaborn h5py jupyter
jupyter lab
```

The notebooks download GPT-2 / GPT-2 XL weights and the quotes dataset from the Hugging Face Hub on first run. Those caches, plus fine-tuning checkpoints, are kept out of the repo with `.gitignore`, so expect a download of a few GB the first time you run `llm_architechture.ipynb`, which uses GPT-2 XL.

To import the standalone modules in your own code, run it from the repo root:

```python
from transformer_decoder import TransformerDecoder, generate_square_subsequent_mask

model = TransformerDecoder(vocab_size=50257, d_model=512, num_heads=8, ff_hidden_dim=2048, dropout=0.1)
```

---

## Author

**Alysa Derks**, M.S. Data Science student at CU Boulder.
