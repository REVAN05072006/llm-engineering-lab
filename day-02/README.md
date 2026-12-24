# Day 2 — Multi-Head Attention & Transformer Block

## Objective

Extend the Day 1 self-attention experiment into a small, inspectable Transformer block. This day focuses on how multiple attention heads, causal masking, residual connections, LayerNorm and a feed-forward network work together.

> **Important:** This is an educational forward-pass implementation with randomly initialized parameters. It demonstrates the computation and tensor flow; it is not a trained language model and its attention weights or outputs should not be interpreted as learned language understanding.

## Concepts implemented

1. **Multi-head attention**
   - Project the input into Query, Key and Value representations.
   - Split the model dimension into multiple attention heads.
   - Calculate scaled dot-product attention independently in each head.
   - Combine the head outputs and apply an output projection.

2. **Causal masking**
   - Apply a lower-triangular mask so a token can attend only to itself and earlier positions.
   - Prevent future-token information from entering a position during autoregressive processing.

3. **Residual connections**
   - Add the attention output to the original input.
   - Add the feed-forward output to the first normalized representation.
   - Preserve a direct path for the incoming representation.

4. **Layer normalization**
   - Normalize each token's feature vector along the model dimension.
   - Apply learnable scale and bias parameters.

5. **Position-wise feed-forward network**
   - Expand the feature dimension with a linear layer.
   - Apply GELU.
   - Project back to the model dimension.
   - Apply the same FFN weights independently at each sequence position.

## Transformer block flow

```text
Input X
  |
  v
Multi-Head Causal Self-Attention
  |
  v
Residual Add: X + Attention(X)
  |
  v
LayerNorm
  |
  v
Feed-Forward Network
  |  Linear -> GELU -> Linear
  v
Residual Add
  |
  v
LayerNorm
  |
  v
Output
```

The implementation uses a **Post-LayerNorm** arrangement:

```text
X1 = LayerNorm(X + MultiHeadAttention(X))
Y  = LayerNorm(X1 + FFN(X1))
```

## Configuration used in the experiment

| Parameter | Value | Meaning |
|---|---:|---|
| `d_model` | 8 | Feature dimension per token |
| `num_heads` | 2 | Number of attention heads |
| `head_dim` | 4 | Features per head |
| `d_ff` | 32 | Hidden dimension inside the FFN |
| Batch size | 1 in the sentence demo | Number of sequences processed together |

The model dimension must be divisible by the number of heads:

```text
head_dim = d_model / num_heads = 8 / 2 = 4
```

## Tensor dimensions

For the sentence `The dog chased the ball.`, the simple demonstration tokenizer produces six tokens.

| Stage | Shape |
|---|---|
| Token IDs | `(1, 6)` |
| Token embeddings | `(1, 6, 8)` |
| Positional embeddings | `(1, 6, 8)` |
| Combined input | `(1, 6, 8)` |
| Q, K, V after head splitting | `(1, 2, 6, 4)` |
| Attention scores per head | `(1, 2, 6, 6)` |
| Attention output | `(1, 6, 8)` |
| FFN expansion | `(1, 6, 32)` |
| FFN output | `(1, 6, 8)` |
| Transformer block output | `(1, 6, 8)` |

The output preserves the input sequence length and model dimension. Attention mixes information across token positions; the FFN transforms each position's feature vector independently (using shared weights).

## Files

```text
day-02/
├── multi_head_attention.py
├── transformer_block.py
├── main.py
└── README.md
```

- **`multi_head_attention.py`** — multi-head scaled dot-product attention, causal mask, head splitting/combining and an interactive sentence/token inspection demo.
- **`transformer_block.py`** — feed-forward network and Transformer block with two residual connections and two LayerNorm layers.
- **`main.py`** — sentence-to-Transformer-block pipeline; prints intermediate tensor shapes and the selected token's representation at each stage.

## Run

Use the Python environment in the `day-02` directory and install PyTorch if it is not already available.

```powershell
python -m pip install torch
python main.py
```

The experiment was run with Python 3.12.4, PyTorch 2.16.0+cpu and NumPy 2.5.5 on CPU.

## Interpreting the output correctly

- A selected token at position (i) can attend only to positions (0) through (i) under the causal mask.
- Attention weights describe how attention is distributed over allowed positions for a head; they are not next-token probabilities.
- Residual connections add the incoming representation to a sublayer's output.
- LayerNorm operates over the feature dimension of each token.
- The FFN temporarily expands the feature dimension from 8 to 32 and projects it back to 8.
- A numerical difference between the input and final output shows that the representation changed. It does **not** measure semantic understanding or model quality.

## Scope and limitations

- The tokenizer in the Day 2 sentence demo is a simple regular-expression tokenizer, not the BPE tokenizer used in Day 1.
- Embeddings and network parameters are randomly initialized.
- No training loop, loss function, optimizer or language dataset is used.
- This day implements the Transformer block's forward computation. The language-model output head and next-token prediction are part of the LLM fundamentals work, not demonstrated by this random block.
