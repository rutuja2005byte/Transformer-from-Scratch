# Transformer from Scratch — Language Translator

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rutuja2005byte/Transformer-from-Scratch/blob/main/transformer_translator.ipynb)

An English-to-French neural machine translation model built from scratch using PyTorch, based on the **Attention Is All You Need** architecture.

The project implements the core Transformer components manually, from tokenization and multi-head attention to training, autoregressive translation and evaluation, without using PyTorch's built-in `nn.Transformer` or a pretrained model.

## Features

- Separate English and French BPE tokenizers using SentencePiece.
- Sinusoidal positional encoding and custom multi-head attention.
- Encoder–decoder architecture with self-attention and cross-attention.
- Causal and padding masks, residual connections and layer normalization.
- Teacher forcing, validation-based checkpointing and greedy decoding.
- BLEU evaluation, training loss plots and cross-attention heatmaps.

## Architecture

```mermaid
flowchart LR
    A[English sentence] --> B[BPE tokens]
    B --> C[Embedding + position]
    C --> D[Transformer encoder]
    E[Previous French tokens] --> F[Embedding + position]
    F --> G[Transformer decoder]
    D -->|Encoder memory| G
    G --> H[Linear projection]
    H --> I[Next French token]
```

The encoder learns contextual representations of the input sentence. The decoder uses masked self-attention over previous target tokens and cross-attention over encoder representations to generate the translation one token at a time.

## Tech Stack

- Python
- PyTorch
- Hugging Face Datasets
- SentencePiece
- SacreBLEU
- Matplotlib
- Google Colab

## Dataset

The model uses the English–French subset of [OPUS Books](https://huggingface.co/datasets/Helsinki-NLP/opus_books). The notebook selects 20,000 sentence pairs, removes exact duplicates, and splits the data before training the tokenizers.

| Split | Sentence pairs before token-length filtering |
| --- | ---: |
| Training | 16,000 |
| Validation | 2,000 |
| Test | 2,000 |

## Model Configuration

| Parameter | Value |
| --- | ---: |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Encoder / decoder layers | 2 each |
| Feed-forward dimension | 512 |
| Vocabulary size | 4,000 per language |
| Maximum sequence length | 64 tokens |
| Trainable parameters | 2,465,696 |
| Dropout | 0.1 |
| Batch size | 32 |
| Epochs | 30 |
| Learning rate | 0.0003 |

## Run Locally or in Colab

1. Open [the notebook](transformer_translator.ipynb) in Google Colab, or clone the repository:

   ```bash
   git clone https://github.com/rutuja2005byte/Transformer-from-Scratch.git
   cd Transformer-from-Scratch
   pip install torch datasets sentencepiece sacrebleu matplotlib notebook
   jupyter notebook transformer_translator.ipynb
   ```

2. Enable a GPU if available and execute the cells sequentially.
3. After training, enter an English sentence in the inference cell.

   ```python
   print(translate("Hello AI."))
   ```

The notebook generates tokenizers, the best model checkpoint and plots under `artifacts/`. These generated files are not bundled with the repository.

## Training & Evaluation

Results from the saved notebook run:

| Metric | Result |
| --- | ---: |
| Initial validation loss | 8.453 |
| Final training loss | 3.288 |
| Best validation loss | 3.886 |
| Test corpus BLEU (200 examples) | 2.18 |

The training loss decreases, but translation quality is still limited: the model can produce incorrect or repetitive sentences. This is an educational baseline focused on understanding Transformer internals, not a production-ready translator.

![Translation Output](img.png)

The translation was close to the expected output but not fully accurate due to the limited size of the training dataset.

## Future Improvements

- Clean language-mismatched and noisy training pairs.
- Train on more parallel sentences and tune model capacity.
- Experiment with learning-rate scheduling and beam search.
- Improve translation quality and evaluate on a larger test set.

## Reference

- Vaswani et al. — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

