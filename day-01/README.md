# Day 1 — Tokenization, Embeddings & Self-Attention

## 1. Project Overview

This project explores the initial stages of how a Transformer-based Large Language Model processes text.

Starting with an ordinary sentence, the project:

1. Splits the input sentence into tokens.
2. Converts tokens into numerical token IDs.
3. Maps token IDs to embedding vectors.
4. Adds positional information to preserve token order.
5. Generates Query, Key and Value (Q, K, V) representations.
6. Calculates attention scores between tokens.
7. Applies scaling and Softmax to obtain attention weights.
8. Uses these weights to calculate the final attention output.

The objective is to understand how raw text is transformed into numerical representations and how self-attention allows tokens to incorporate information from their surrounding context.

**Example input:** `I deposited money at the bank`

The project processes this sentence through each of the stages described below.

---

## 2. Technologies and Libraries Used

| Technology | Purpose | Why it was chosen |
|---|---|---|
| Python | Primary programming language | Provides a practical ecosystem for AI and machine learning development. |
| tiktoken | Tokenization | Provides fast Byte Pair Encoding (BPE) tokenization and the `cl100k_base` encoding used in OpenAI's ecosystem. |
| PyTorch | Tensor operations and neural network implementation | Provides the building blocks required to implement embeddings, projections and attention. |
| `torch.nn.Embedding` | Token and positional embeddings | Maps integer IDs to learnable numerical vectors. |
| `torch.nn.Linear` | Query, Key and Value projections | Transforms input embeddings into Q, K and V representations. |
| `torch.nn.functional.softmax` | Attention normalization | Converts attention scores into normalized weights. |
| `torch.nn.MultiheadAttention` | Contextual embedding experiment | Provides a built-in multi-head attention implementation for comparison. |
| `torch.nn.LayerNorm` | Normalization | Demonstrates normalization after an attention operation. |
| `math` | Attention scaling | Calculates the square root of the embedding dimension. |

---

## 3. Tokenization

### What happens?

Tokenization converts text into smaller units called **tokens** and maps those tokens to integer IDs. A token can be a complete word, part of a word, punctuation, whitespace-associated text, or another unit defined by the tokenizer.

This implementation uses **tiktoken** with the `cl100k_base` encoding, a BPE tokenizer used in OpenAI's ecosystem.

**Example input:**

```text
I deposited money at the bank
```

The tokenizer splits the sentence into tokens and assigns each token an integer ID. The exact token boundaries and IDs are determined by the selected encoding.

The project also implements decoding, which converts token IDs back into text.

### Implementation

File: `src/tokenizer.py`

The `Tokenizer` class provides:

- `encode()` — converts text into token IDs.
- `decode()` — reconstructs text from token IDs.
- `vocab_size` — returns the tokenizer vocabulary size.
- `display_tokens()` — displays individual tokens alongside their IDs.

**Why tiktoken?**

Rather than creating a tokenizer from scratch, we use an established implementation so that the experiment resembles a practical LLM workflow. This lets us focus on how token IDs are used by the neural network.

---

## 4. Token Embeddings

### What happens?

Token IDs are integers, but the numerical magnitude of an ID does not represent the meaning of a token. We therefore map each token ID to a vector called an **embedding**.

PyTorch's `nn.Embedding` performs this lookup using a trainable embedding matrix.

### Embedding matrix

The embedding matrix is represented as:

```math
E \in \mathbb{R}^{V \times d}
```

Where:

- `E` is the embedding matrix.
- `V` is the vocabulary size.
- `d` is the embedding dimension.

For this experiment:

- `V = 100277`, the vocabulary size reported by the selected `cl100k_base` encoding.
- `d = 16`, the chosen embedding dimension.

Therefore:

```math
E \in \mathbb{R}^{100277 \times 16}
```

Each row corresponds to a token ID and contains its 16-dimensional embedding vector.

### Why 16 dimensions?

The dimension was chosen as a small experimental value to keep the implementation computationally manageable and make the numerical representations easier to inspect. It is an implementation choice, not a requirement of tokenization or attention.

A larger embedding dimension gives the model more representational capacity to encode patterns and distinctions, but it also increases memory use and computation. The appropriate dimension depends on the model architecture, data and available resources.

### Static embeddings

An embedding lookup by itself is **static**: the same token ID retrieves the same vector regardless of the sentence in which it appears.

For example:

- `The cat is sleeping.`
- `The cat is playing.`

The initial embedding lookup for `cat` is the same in both sentences. It does not yet incorporate the surrounding words.

To allow token representations to incorporate context, we add positional information and apply self-attention.

---

## 5. Positional Embeddings

### Why are they necessary?

Token embeddings alone do not explicitly tell the model where each token occurs in a sequence. Word order matters:

- `The dog chased the cat.`
- `The cat chased the dog.`

The same words can express different meanings when their order changes.

This project uses a learned positional embedding table, implemented with another `nn.Embedding` layer, to produce a vector for each position.

### Combining token and positional information

The two vectors are added:

```math
X = E_{token} + E_{position}
```

Where:

- `E_token` is the token embedding.
- `E_position` is the positional embedding.
- `X` is the combined input passed to the attention layer.

Each token representation now includes its initial token information and its position in the sequence.

---

## 6. Self-Attention

### Why do we need attention?

Consider the token `bank` in these sentences:

1. `I deposited money at the bank.`
2. `I sat beside the river bank.`

The initial embedding lookup for the same token ID is identical in both cases. However, the surrounding words provide different contexts.

Self-attention allows each token to gather information from other tokens in the sequence and produce a context-enriched representation.

### Query, Key and Value

The combined input `X` is passed through three separate learned linear projections:

```math
Q = XW_Q + b_Q
```

```math
K = XW_K + b_K
```

```math
V = XW_V + b_V
```

- **Query (Q):** represents what information a token is looking for.
- **Key (K):** represents what each token offers for matching against a query.
- **Value (V):** contains the information that can be contributed to the output.

### Attention scores

The Query and Key matrices are multiplied to calculate pairwise scores:

```math
S = QK^T
```

Each score indicates how strongly a token's query matches another token's key.

### Scaling

The scores are divided by the square root of the key dimension:

```math
S_{scaled} = \frac{QK^T}{\sqrt{d_k}}
```

Scaling helps control the magnitude of the scores before Softmax.

### Softmax and attention weights

Softmax converts the scaled scores into normalized attention weights:

```math
A = \operatorname{Softmax}(S_{scaled})
```

The weights in each row sum to approximately 1. Each row describes how one token distributes its attention across the tokens in the sequence.

These are attention-allocation weights, not probabilities of the next generated token.

### Final attention output

The attention weights are multiplied by the Value matrix:

```math
O = AV
```

This produces a weighted combination of Value vectors for every token. The resulting output contains information gathered from across the sequence.

---

## 7. How the Project Processes an Input

Consider:

```text
I deposited money at the bank
```

The sentence is processed in this order:

| Stage | Operation | Result |
|---|---|---|
| 1 | Tokenization | The sentence is divided into tokens. |
| 2 | Token ID mapping | Each token is represented by an integer ID. |
| 3 | Token embedding | Each ID is mapped to a 16-dimensional vector. |
| 4 | Positional embedding | Each position receives a positional vector. |
| 5 | Embedding combination | Token and positional vectors are added. |
| 6 | Q, K, V projections | Three representations are generated for every token. |
| 7 | Attention scores | Query-Key relationships are calculated. |
| 8 | Scaling | Scores are divided by the square root of the key dimension. |
| 9 | Softmax | Scores become normalized attention weights. |
| 10 | Attention output | Weighted Value vectors are combined. |

### Understanding the tensor dimensions

For an input containing six tokens and a batch size of one:

| Representation | Tensor shape |
|---|---|
| Token IDs | `(1, 6)` |
| Token embeddings | `(1, 6, 16)` |
| Positional embeddings | `(1, 6, 16)` |
| Combined input | `(1, 6, 16)` |
| Query | `(1, 6, 16)` |
| Key | `(1, 6, 16)` |
| Value | `(1, 6, 16)` |
| Attention scores | `(1, 6, 6)` |
| Attention weights | `(1, 6, 6)` |
| Final attention output | `(1, 6, 16)` |

The first dimension is the batch size, the second is the sequence length, and the third (where present) is the embedding dimension.

---

## 8. Project Structure

```text
llm-engineering-lab/
│
├── day-01/
│   ├── src/
│   │   ├── tokenizer.py
│   │   ├── embeddings.py
│   │   ├── attention.py
│   │   └── main.py
│   │
│   ├── tests/
│   │   └── test_embeddings.py
│   │
│   └── README.md
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Source files

- `tokenizer.py` — implements text encoding, decoding and token inspection.
- `embeddings.py` — explores token embeddings, positional embeddings and contextualization using PyTorch's built-in multi-head attention.
- `attention.py` — implements self-attention manually using Query, Key and Value projections.
- `main.py` — connects tokenization, embedding generation and the custom self-attention implementation into one executable pipeline.

---

## 9. Implementation Notes and Limitations

This is an educational implementation of the initial stages of an LLM processing pipeline.

- The embedding and attention parameters are randomly initialized. The model has not been trained on a language dataset.
- The project demonstrates contextualization computations, but it does not possess learned language understanding.
- The custom implementation in `attention.py` is single-head and bidirectional. It does not currently implement causal masking or a complete Transformer block.
- The experiment in `embeddings.py` separately uses PyTorch's built-in multi-head attention.
- The attention weights are intermediate computational values; they should not be treated as definitive explanations of a model's semantic reasoning.

These distinctions matter when comparing this experiment with a trained, production-grade autoregressive LLM.

---

## 10. Concepts Covered

- Text tokenization and token IDs.
- Vocabulary and embedding matrices.
- Static token embeddings.
- Positional embeddings.
- Contextual representations.
- Query, Key and Value projections.
- Attention scores and scaling.
- Softmax normalization.
- Weighted Value aggregation.
- Tensor dimensions and shapes.
- The initial processing pipeline of a Transformer-based language model.

**Day 1 objective:** Understand how a sentence is transformed from raw text into numerical representations and how self-attention combines information across tokens.
