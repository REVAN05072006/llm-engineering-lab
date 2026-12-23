
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):

    def __init__(self, embedding_dim: int = 16):

        super().__init__()

        self.embedding_dim = embedding_dim

        # Learnable Q, K and V projections
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):

        # Generate Query, Key and Value
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate raw attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Scale scores
        scaled_scores = scores / math.sqrt(self.embedding_dim)

        # Apply Softmax
        attention_weights = F.softmax(scaled_scores, dim=-1)

        # Calculate weighted Value vectors
        output = torch.matmul(attention_weights, V)

        return Q, K, V, scores, scaled_scores, attention_weights, output


def print_tensor(name, tensor):

    print(f"\n{'=' * 65}")
    print(name)
    print(f"{'=' * 65}")

    print(tensor.detach().squeeze(0))


def main():

    torch.manual_seed(42)

    # Five tokens, each with 16 dimensions
    x = torch.randn(1, 5, 16)

    attention = SelfAttention(embedding_dim=16)
    attention.eval()

    with torch.no_grad():

        Q, K, V, scores, scaled_scores, weights, output = attention(x)

    print("\nINPUT")
    print_tensor("Input embeddings (X)", x)

    print_tensor("QUERY (Q)", Q)
    print_tensor("KEY (K)", K)
    print_tensor("VALUE (V)", V)

    print_tensor("RAW ATTENTION SCORES (Q × K.T)", scores)
    print_tensor("SCALED ATTENTION SCORES", scaled_scores)
    print_tensor("ATTENTION WEIGHTS (SOFTMAX)", weights)

    print_tensor("FINAL ATTENTION OUTPUT", output)

    print("\n" + "=" * 65)
    print("SHAPE SUMMARY")
    print("=" * 65)

    print("Input:", x.shape)
    print("Q:", Q.shape)
    print("K:", K.shape)
    print("V:", V.shape)
    print("Scores:", scores.shape)
    print("Attention weights:", weights.shape)
    print("Output:", output.shape)


if __name__ == "__main__":
    main()
