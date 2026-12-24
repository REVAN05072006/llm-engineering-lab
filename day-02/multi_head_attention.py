
import torch
import torch.nn as nn
import math
import re


# ============================================================
# 1. MULTI-HEAD ATTENTION
# ============================================================

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):

        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.output_projection = nn.Linear(d_model, d_model)

    def split_heads(self, x):

        batch_size, seq_length, _ = x.shape

        x = x.reshape(
            batch_size,
            seq_length,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(1, 2)

    def forward(self, x):

        batch_size, seq_length, _ = x.shape

        Q = self.split_heads(self.query(x))
        K = self.split_heads(self.key(x))
        V = self.split_heads(self.value(x))

        raw_scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        scaled_scores = raw_scores / math.sqrt(self.head_dim)

        # GPT-style causal masking
        causal_mask = torch.tril(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool
            )
        )

        masked_scores = scaled_scores.masked_fill(
            ~causal_mask,
            float("-inf")
        )

        attention_weights = torch.softmax(
            masked_scores,
            dim=-1
        )

        # Individual Value contributions
        weighted_contributions = (
            attention_weights.unsqueeze(-1) *
            V.unsqueeze(-3)
        )

        # Aggregate Value contributions
        head_outputs = weighted_contributions.sum(dim=-2)

        # Concatenate heads
        concatenated = (
            head_outputs.transpose(1, 2)
            .contiguous()
            .reshape(batch_size, seq_length, self.d_model)
        )

        output = self.output_projection(concatenated)

        details = {
            "Q": Q,
            "K": K,
            "V": V,
            "raw_scores": raw_scores,
            "scaled_scores": scaled_scores,
            "masked_scores": masked_scores,
            "causal_mask": causal_mask,
            "attention_weights": attention_weights,
            "weighted_contributions": weighted_contributions,
            "head_outputs": head_outputs,
            "concatenated": concatenated,
            "output": output
        }

        return output, details


# ============================================================
# 2. TARGET WORD INSPECTOR
# ============================================================

def inspect_target_word(tokens, target_index, x, details):

    target_word = tokens[target_index]

    print("\n" + "=" * 75)
    print("                 TARGET WORD INVESTIGATION")
    print("=" * 75)

    print("\nSentence:", " ".join(tokens))
    print("Target word:", target_word)
    print("Target position:", target_index)

    original = x[0, target_index].detach()

    print("\nORIGINAL TARGET REPRESENTATION")
    print(original)

    # Investigate each attention head
    for head in range(details["Q"].shape[1]):

        print("\n" + "#" * 75)
        print(f"                         HEAD {head + 1}")
        print("#" * 75)

        query = details["Q"][0, head, target_index].detach()
        keys = details["K"][0, head].detach()
        values = details["V"][0, head].detach()

        raw = details["raw_scores"][0, head, target_index]
        scaled = details["scaled_scores"][0, head, target_index]
        weights = details["attention_weights"][0, head, target_index]

        print("\n1. TARGET QUERY VECTOR")
        print(query)

        print("\n2. KEY VECTORS")

        for i, token in enumerate(tokens):
            print(f"{token:15} {keys[i]}")

        print("\n3. VALUE VECTORS")

        for i, token in enumerate(tokens):
            print(f"{token:15} {values[i]}")

        print("\n4. ATTENTION SCORE CALCULATIONS")

        for i, token in enumerate(tokens):

            dot_product = torch.dot(query, keys[i])

            print(
                f"{token:15} "
                f"Raw: {raw[i].item():9.5f} "
                f"Scaled: {scaled[i].item():9.5f}"
            )

        print("\n5. CAUSAL MASK")

        for i, token in enumerate(tokens):

            status = (
                "ALLOWED"
                if details["causal_mask"][target_index, i]
                else "BLOCKED"
            )

            print(f"{token:15} {status}")

        print("\n6. ATTENTION WEIGHTS")

        for i, token in enumerate(tokens):

            print(
                f"{token:15} "
                f"{weights[i].item() * 100:8.3f}%"
            )

        print("\n7. WEIGHTED VALUE CONTRIBUTIONS")

        contributions = details[
            "weighted_contributions"
        ][0, head, target_index]

        for i, token in enumerate(tokens):

            print(f"\nToken: {token}")

            print("Attention weight:", weights[i].item())

            print("Original Value:", values[i])

            print("Weighted contribution:", contributions[i].detach())

        head_output = details[
            "head_outputs"
        ][0, head, target_index].detach()

        print("\n8. AGGREGATED HEAD OUTPUT")
        print(head_output)

    # Combined head outputs
    combined = details[
        "concatenated"
    ][0, target_index].detach()

    projected = details[
        "output"
    ][0, target_index].detach()

    difference = projected - original

    print("\n" + "=" * 75)
    print("                 FINAL COMPARISON")
    print("=" * 75)

    print("\nConcatenated heads:")
    print(combined)

    print("\nAfter output projection:")
    print(projected)

    print("\nOriginal representation:")
    print(original)

    print("\nNumerical change:")
    print(difference)

    print("\nAbsolute change:")
    print(difference.abs())

    print("\nMean absolute change:")
    print(difference.abs().mean().item())


# ============================================================
# 3. INPUT PROCESSING
# ============================================================

def tokenize(sentence):

    # Keep punctuation as separate tokens
    return re.findall(r"\w+|[^\w\s]", sentence)


def get_target_index(tokens, target_word):

    matches = [
        i for i, token in enumerate(tokens)
        if token.lower() == target_word.lower()
    ]

    if not matches:
        raise ValueError("Target word was not found in the sentence.")

    if len(matches) > 1:

        print("\nThis word occurs more than once:")

        for i in matches:
            print(f"Position {i}: {tokens[i]}")

        while True:

            try:
                selected = int(input("Enter the position to investigate: "))

                if selected in matches:
                    return selected

                print("Choose one of the displayed positions.")

            except ValueError:
                print("Enter a valid integer.")

    return matches[0]


# ============================================================
# 4. MAIN EXPERIMENT
# ============================================================

def main():

    torch.manual_seed(42)

    print("=" * 65)
    print("              TRANSFORMER WORD INSPECTOR")
    print("=" * 65)

    # User input
    sentence = input("\nEnter your sentence: ").strip()

    if not sentence:
        print("Sentence cannot be empty.")
        return

    tokens = tokenize(sentence)

    target_word = input("Enter the target word: ").strip()

    if not target_word:
        print("Target word cannot be empty.")
        return

    try:
        target_index = get_target_index(tokens, target_word)

    except ValueError as error:
        print(error)
        return

    # Configuration
    d_model = 8
    num_heads = 2
    max_sequence_length = 128

    if len(tokens) > max_sequence_length:
        print("Sentence is too long for this experiment.")
        return

    # Create vocabulary for this sentence
    vocabulary = {
        token: index
        for index, token in enumerate(sorted(set(tokens)))
    }

    token_ids = torch.tensor(
        [[vocabulary[token] for token in tokens]],
        dtype=torch.long
    )

    # Token embeddings
    embedding = nn.Embedding(
        len(vocabulary),
        d_model
    )

    # Positional embeddings
    positional_embedding = nn.Embedding(
        max_sequence_length,
        d_model
    )

    positions = torch.arange(
        len(tokens)
    ).unsqueeze(0)

    # Combine token and positional embeddings
    x = (
        embedding(token_ids) +
        positional_embedding(positions)
    )

    # Initialize attention
    attention = MultiHeadAttention(
        d_model=d_model,
        num_heads=num_heads
    )

    attention.eval()

    # Execute attention
    with torch.no_grad():

        output, details = attention(x)

        inspect_target_word(
            tokens=tokens,
            target_index=target_index,
            x=x,
            details=details
        )

    print("\nExperiment completed!")


if __name__ == "__main__":
    main()
