# Oscillatory Neural Language Model (ONLM)

A novel language model architecture combining **Kuramoto oscillator dynamics** with causal self-attention for autoregressive text generation.

## Architecture

Each transformer layer contains both an **OscillatorBlock** (coupled Kuramoto oscillators) and a **Multi-Head Attention** block:

```
Input → Embedding + Position → [OscillatorBlock → Attention → LayerNorm] × N → Head
```

The oscillator layer operates in the complex plane with:
- Learned natural frequencies (ω)
- Antisymmetric coupling matrix (K)
- Analytical closed-form recurrence
- Chunk-wise parallel processing (32 tokens)

## Results

| Model | Params | Tokens | Val Loss | Dataset |
|-------|--------|--------|----------|---------|
| **Oscillator 32M** | 19.7M | 2B FR | **3.50** | Lucie |
| **Oscillator 100M 4L** | 103M | 1.4B FR | **5.37** | Lucie |
| Stentor-30M | 30.4M | 600M EN | 3.50 | FineWeb-Edu |
| GPT-2 Small | 117M | 40B EN | 3.38 | WebText |

## Key Finding: Causal Masking Bug

Oscillator-attention hybrids **require** `is_causal=True` in the attention layer. Without it, the model learns bidirectional shortcuts that collapse generation quality (repetition loops), despite appearing to train normally (loss decreasing).

## Files

- `WHITE_PAPER.md` — Full technical paper
- `model_def.py` — Model architecture definition
- `train_fr_100m_4l.py` — Training script for 100M French model

## Training

```bash
# Requires: PyTorch + ROCm (AMD GPU) or CUDA (NVIDIA GPU)
python train_fr_100m_4l.py
```

## Hardware

- **Trained on**: AMD Radeon RX 7900 XT (21.5 GB VRAM)
- **Framework**: PyTorch 2.9.0 + ROCm 2.9.0
- **Dataset**: Lucie French corpus (2B tokens) + Fine-French (5B tokens)

## License

CC BY-NC-ND 4.0 — No commercial use, no derivatives, attribution required.

See [LICENSE](LICENSE) for details.
