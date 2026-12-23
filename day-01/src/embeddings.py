
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken


class ContextualEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 16,
        max_sequence_length: int = 512,
        num_heads: int = 4
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.position_embedding = nn.Embedding(
            max_sequence_length, embedding_dim
        )

        self.self_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, token_ids):

        token_ids = torch.tensor(
            token_ids, dtype=torch.long
        ).unsqueeze(0)

        sequence_length = token_ids.shape[1]

        positions = torch.arange(
            sequence_length
        ).unsqueeze(0)

        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        attention_output, attention_weights = self.self_attention(
            x, x, x,
            need_weights=True
        )

        contextual_vectors = self.layer_norm(
            x + attention_output
        )

        return contextual_vectors.squeeze(0), attention_weights.squeeze(0)


def print_attention(tokenizer, token_ids, weights, position):

    print("\nAttention distribution:")

    for index, weight in enumerate(weights[position]):

        token = tokenizer.decode([token_ids[index]])

        print(
            f"  Position {index:<3} "
            f"Token: {repr(token):<15} "
            f"Weight: {weight.item():.6f}"
        )


def main():

    tokenizer = tiktoken.get_encoding("cl100k_base")

    print("=" * 65)
    print("       INTERACTIVE CONTEXTUAL EMBEDDING EXPERIMENT")
    print("=" * 65)

    sentence1 = input("\nEnter first sentence: ")
    sentence2 = input("Enter second sentence: ")

    if not sentence1.strip() or not sentence2.strip():
        print("Both sentences must contain text.")
        return

    token_ids_1 = tokenizer.encode(sentence1)
    token_ids_2 = tokenizer.encode(sentence2)

    if (
        len(token_ids_1) > 512
        or len(token_ids_2) > 512
    ):
        print("Each sentence must contain at most 512 tokens.")
        return

    model = ContextualEmbedding(
        vocab_size=tokenizer.n_vocab,
        embedding_dim=16,
        num_heads=4
    )

    model.eval()

    with torch.no_grad():

        contextual_1, attention_1 = model(token_ids_1)
        contextual_2, attention_2 = model(token_ids_2)

    shared_token_ids = set(token_ids_1) & set(token_ids_2)

    print("\n" + "=" * 65)
    print("CONTEXTUALISATION COMPARISON")
    print("=" * 65)

    if not shared_token_ids:
        print("No shared token IDs found.")
        return

    for token_id in sorted(shared_token_ids):

        positions_1 = [
            i for i, value in enumerate(token_ids_1)
            if value == token_id
        ]

        positions_2 = [
            i for i, value in enumerate(token_ids_2)
            if value == token_id
        ]

        token = tokenizer.decode([token_id])

        print("\n" + "-" * 65)
        print(f"Shared token: {repr(token)}")
        print(f"Token ID: {token_id}")

        # Same token embedding lookup
        static_vector = model.token_embedding(
            torch.tensor(token_id)
        )

        for pos1, pos2 in zip(positions_1, positions_2):

            vector1 = contextual_1[pos1]
            vector2 = contextual_2[pos2]

            similarity = F.cosine_similarity(
                vector1.unsqueeze(0),
                vector2.unsqueeze(0)
            ).item()

            distance = torch.linalg.vector_norm(
                vector1 - vector2
            ).item()

            print(f"\nPosition in sentence 1: {pos1}")
            print(f"Position in sentence 2: {pos2}")

            print(
                "Initial embedding identical:",
                torch.allclose(
                    static_vector,
                    model.token_embedding(torch.tensor(token_id))
                )
            )

            print(
                "Contextual vectors identical:",
                torch.allclose(vector1, vector2)
            )

            print(f"Cosine similarity: {similarity:.6f}")
            print(f"L2 distance: {distance:.6f}")

            print("\nSentence 1 contextual vector:")
            print(vector1.tolist())

            print("\nSentence 2 contextual vector:")
            print(vector2.tolist())

            print("\nSENTENCE 1 ATTENTION")
            print_attention(
                tokenizer,
                token_ids_1,
                attention_1,
                pos1
            )

            print("\nSENTENCE 2 ATTENTION")
            print_attention(
                tokenizer,
                token_ids_2,
                attention_2,
                pos2
            )

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()