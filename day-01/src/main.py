
import torch
import torch.nn as nn

from tokenizer import Tokenizer
from attention import SelfAttention


def print_tensor(name, tensor):

    print(f"\n{'=' * 65}")
    print(name)
    print(f"{'=' * 65}")

    print(tensor.detach().squeeze(0))


def main():

    torch.manual_seed(42)

    print("=" * 65)
    print("             MINI TRANSFORMER INPUT PIPELINE")
    print("=" * 65)

    # --------------------------------------------------
    # STEP 1: TOKENIZATION
    # --------------------------------------------------

    tokenizer = Tokenizer()

    sentence = input("\nEnter a sentence: ")

    if not sentence.strip():
        print("Please enter a valid sentence.")
        return

    token_ids = tokenizer.encode(sentence)

    print("\nTOKENIZATION")
    print("-" * 65)

    for index, token_id in enumerate(token_ids):

        token = tokenizer.encoder.decode([token_id])

        print(
            f"Position: {index:<5}"
            f"Token: {repr(token):<20}"
            f"ID: {token_id}"
        )

    print("\nTotal tokens:", len(token_ids))

    # --------------------------------------------------
    # STEP 2: TOKEN EMBEDDINGS
    # --------------------------------------------------

    embedding_dim = 16
    max_sequence_length = 512

    token_embedding = nn.Embedding(
        tokenizer.vocab_size,
        embedding_dim
    )

    position_embedding = nn.Embedding(
        max_sequence_length,
        embedding_dim
    )

    token_tensor = torch.tensor(
        token_ids,
        dtype=torch.long
    ).unsqueeze(0)

    sequence_length = token_tensor.shape[1]

    positions = torch.arange(
        sequence_length
    ).unsqueeze(0)

    token_vectors = token_embedding(token_tensor)

    position_vectors = position_embedding(positions)

    # Combine token and positional information
    X = token_vectors + position_vectors

    print("\nEMBEDDINGS")
    print("-" * 65)

    print_tensor("TOKEN EMBEDDINGS", token_vectors)

    print_tensor("POSITION EMBEDDINGS", position_vectors)

    print_tensor("COMBINED INPUT (X)", X)

    # --------------------------------------------------
    # STEP 3: SELF-ATTENTION
    # --------------------------------------------------

    attention = SelfAttention(
        embedding_dim=embedding_dim
    )

    attention.eval()

    with torch.no_grad():

        (
            Q,
            K,
            V,
            scores,
            scaled_scores,
            attention_weights,
            output
        ) = attention(X)

    print("\nSELF-ATTENTION")
    print("-" * 65)

    print_tensor("QUERY (Q)", Q)

    print_tensor("KEY (K)", K)

    print_tensor("VALUE (V)", V)

    print_tensor("RAW ATTENTION SCORES", scores)

    print_tensor("SCALED ATTENTION SCORES", scaled_scores)

    print_tensor("ATTENTION WEIGHTS", attention_weights)

    print_tensor("FINAL ATTENTION OUTPUT", output)

    # --------------------------------------------------
    # STEP 4: SHAPE SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("PIPELINE SHAPE SUMMARY")
    print("=" * 65)

    print("Token IDs:", token_tensor.shape)
    print("Token embeddings:", token_vectors.shape)
    print("Position embeddings:", position_vectors.shape)
    print("Combined input:", X.shape)

    print("Q:", Q.shape)
    print("K:", K.shape)
    print("V:", V.shape)

    print("Attention scores:", scores.shape)
    print("Attention weights:", attention_weights.shape)
    print("Final output:", output.shape)

    print("\nPIPELINE EXECUTION COMPLETE!")


if __name__ == "__main__":
    main()