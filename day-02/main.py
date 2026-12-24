
import re
import torch
import torch.nn as nn

from transformer_block import TransformerBlock


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

torch.manual_seed(42)

D_MODEL = 8
NUM_HEADS = 2
D_FF = 32

DEFAULT_SENTENCE = "The dog chased the ball because it was excited."


# --------------------------------------------------
# 1. TOKENIZATION
# --------------------------------------------------

def tokenize(sentence):
    """
    Simple educational tokenizer.
    Separates words and punctuation.
    """
    return re.findall(r"\w+|[^\w\s]", sentence)


# --------------------------------------------------
# 2. TOKEN AND POSITION EMBEDDINGS
# --------------------------------------------------

def create_embeddings(tokens):
    vocab = {
        token: index
        for index, token in enumerate(dict.fromkeys(tokens))
    }

    token_ids = torch.tensor(
        [[vocab[token] for token in tokens]],
        dtype=torch.long
    )

    vocab_size = len(vocab)
    sequence_length = len(tokens)

    token_embedding_layer = nn.Embedding(
        vocab_size,
        D_MODEL
    )

    position_embedding_layer = nn.Embedding(
        sequence_length,
        D_MODEL
    )

    token_embeddings = token_embedding_layer(token_ids)

    positions = torch.arange(
        sequence_length
    ).unsqueeze(0)

    positional_embeddings = position_embedding_layer(positions)

    combined_embeddings = (
        token_embeddings + positional_embeddings
    )

    return (
        vocab,
        token_ids,
        token_embeddings,
        positional_embeddings,
        combined_embeddings
    )


# --------------------------------------------------
# 3. SELECT TARGET TOKEN
# --------------------------------------------------

def select_target(tokens):
    while True:
        target = input(
            "\nWhich word do you want to inspect? "
        ).strip()

        matching_positions = [
            i for i, token in enumerate(tokens)
            if token.lower() == target.lower()
        ]

        if not matching_positions:
            print("Word not found. Try again.")
            continue

        if len(matching_positions) == 1:
            return matching_positions[0]

        print("\nThis word occurs multiple times:")

        for index, position in enumerate(matching_positions):
            print(
                f"{index + 1}. Position {position}: "
                f"{tokens[position]}"
            )

        try:
            choice = int(input("Choose occurrence: "))

            if 1 <= choice <= len(matching_positions):
                return matching_positions[choice - 1]

        except ValueError:
            pass

        print("Invalid selection.")


# --------------------------------------------------
# 4. DISPLAY VECTOR
# --------------------------------------------------

def display_vector(label, vector):
    print(f"\n{label}")
    print(vector.detach().squeeze().tolist())


# --------------------------------------------------
# 5. MAIN PIPELINE
# --------------------------------------------------

def main():

    print("=" * 65)
    print("TRANSFORMER BLOCK — COMPLETE SENTENCE PIPELINE")
    print("=" * 65)

    sentence = input(
        f"\nEnter a sentence (press Enter for default): "
    ).strip()

    if not sentence:
        sentence = DEFAULT_SENTENCE

    tokens = tokenize(sentence)

    print("\n1. TOKENIZATION")
    print("-" * 65)

    print("Sentence:", sentence)
    print("Tokens:", tokens)

    (
        vocab,
        token_ids,
        token_embeddings,
        positional_embeddings,
        combined_embeddings
    ) = create_embeddings(tokens)

    print("\n2. TOKEN IDS")
    print("-" * 65)

    for i, token in enumerate(tokens):
        print(
            f"Position {i:2} | "
            f"Token: {token:12} | "
            f"ID: {token_ids[0, i].item()}"
        )

    print("\n3. EMBEDDING SHAPES")
    print("-" * 65)

    print("Token IDs:", token_ids.shape)
    print("Token embeddings:", token_embeddings.shape)
    print("Positional embeddings:", positional_embeddings.shape)
    print("Combined embeddings:", combined_embeddings.shape)

    target_index = select_target(tokens)
    target_token = tokens[target_index]

    print("\n4. SELECTED TOKEN")
    print("-" * 65)

    print("Token:", target_token)
    print("Position:", target_index)

    display_vector(
        "Token embedding:",
        token_embeddings[0, target_index]
    )

    display_vector(
        "Positional embedding:",
        positional_embeddings[0, target_index]
    )

    display_vector(
        "Combined representation:",
        combined_embeddings[0, target_index]
    )

    # --------------------------------------------------
    # 5. TRANSFORMER BLOCK
    # --------------------------------------------------

    transformer = TransformerBlock(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF
    )

    transformer.eval()

    with torch.no_grad():

        final_output, details = transformer(
            combined_embeddings
        )

    print("\n5. TRANSFORMER BLOCK")
    print("-" * 65)

    print("Input shape:", combined_embeddings.shape)
    print("Output shape:", final_output.shape)

    # --------------------------------------------------
    # 6. INSPECT EVERY STAGE
    # --------------------------------------------------

    print("\n6. SELECTED TOKEN — STAGE-BY-STAGE")
    print("-" * 65)

    original = combined_embeddings[0, target_index]

    attention = details["attention_output"][0, target_index]

    first_residual = details["first_residual"][0, target_index]

    first_normalized = details["first_normalized"][0, target_index]

    linear1 = details["ffn_details"]["linear1_output"][0, target_index]

    activation = details["ffn_details"]["activation_output"][0, target_index]

    ffn_output = details["ffn_output"][0, target_index]

    second_residual = details["second_residual"][0, target_index]

    final = final_output[0, target_index]

    display_vector("Original combined embedding:", original)

    display_vector("Multi-Head Attention output:", attention)

    display_vector("First residual addition:", first_residual)

    display_vector("First LayerNorm:", first_normalized)

    display_vector("FFN — First Linear layer (8 → 32):", linear1)

    display_vector("FFN — GELU activation:", activation)

    display_vector("FFN — Second Linear layer (32 → 8):", ffn_output)

    display_vector("Second residual addition:", second_residual)

    display_vector("Second LayerNorm — FINAL:", final)

    # --------------------------------------------------
    # 7. FINAL COMPARISON
    # --------------------------------------------------

    print("\n7. ORIGINAL VS FINAL REPRESENTATION")
    print("-" * 65)

    difference = final - original

    print("Original:", original.tolist())
    print("Final:   ", final.tolist())
    print("Change:  ", difference.tolist())

    print(
        "\nMean absolute change:",
        torch.mean(torch.abs(difference)).item()
    )

    print("\n" + "=" * 65)
    print("TRANSFORMER BLOCK EXECUTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
