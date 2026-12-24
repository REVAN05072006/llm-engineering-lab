
import torch
import torch.nn as nn
from multi_head_attention import MultiHeadAttention


# ============================================================
# 1. FEED-FORWARD NETWORK
# ============================================================

class FeedForwardNetwork(nn.Module):

    def __init__(self, d_model, d_ff=None):

        super().__init__()

        # Default: expand feature dimension by 4 times
        if d_ff is None:
            d_ff = 4 * d_model

        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.GELU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):

        # First linear transformation
        linear1_output = self.linear1(x)

        # Nonlinear activation
        activation_output = self.activation(linear1_output)

        # Project back to original dimension
        linear2_output = self.linear2(activation_output)

        details = {
            "ffn_input": x,
            "linear1_output": linear1_output,
            "activation_output": activation_output,
            "linear2_output": linear2_output
        }

        return linear2_output, details


# ============================================================
# 2. COMPLETE TRANSFORMER BLOCK
# ============================================================

class TransformerBlock(nn.Module):

    def __init__(self, d_model, num_heads, d_ff=None):

        super().__init__()

        # Multi-head attention
        self.attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads
        )

        # First normalization
        self.layer_norm1 = nn.LayerNorm(d_model)

        # Feed-forward network
        self.ffn = FeedForwardNetwork(
            d_model=d_model,
            d_ff=d_ff
        )

        # Second normalization
        self.layer_norm2 = nn.LayerNorm(d_model)

    def forward(self, x):

        # ----------------------------------------------------
        # STAGE 1: MULTI-HEAD ATTENTION
        # ----------------------------------------------------

        original_input = x

        attention_output, attention_details = self.attention(x)

        # ----------------------------------------------------
        # STAGE 2: FIRST RESIDUAL CONNECTION
        # ----------------------------------------------------

        first_residual = original_input + attention_output

        # ----------------------------------------------------
        # STAGE 3: FIRST LAYER NORMALIZATION
        # ----------------------------------------------------

        first_normalized = self.layer_norm1(first_residual)

        # ----------------------------------------------------
        # STAGE 4: FEED-FORWARD NETWORK
        # ----------------------------------------------------

        ffn_output, ffn_details = self.ffn(first_normalized)

        # ----------------------------------------------------
        # STAGE 5: SECOND RESIDUAL CONNECTION
        # ----------------------------------------------------

        second_residual = first_normalized + ffn_output

        # ----------------------------------------------------
        # STAGE 6: SECOND LAYER NORMALIZATION
        # ----------------------------------------------------

        final_output = self.layer_norm2(second_residual)

        details = {

            "original_input": original_input,

            "attention_output": attention_output,
            "attention_details": attention_details,

            "first_residual": first_residual,
            "first_normalized": first_normalized,

            "ffn_output": ffn_output,
            "ffn_details": ffn_details,

            "second_residual": second_residual,

            "final_output": final_output
        }

        return final_output, details


# ============================================================
# 3. DISPLAY FFN DIAGNOSTICS
# ============================================================

def display_ffn_diagnostics(details, target_index):

    def get_vector(key):
        return details[key][0, target_index].detach()

    original = get_vector("original_input")
    attention = get_vector("attention_output")
    first_residual = get_vector("first_residual")
    first_normalized = get_vector("first_normalized")

    ffn_output = get_vector("ffn_output")
    second_residual = get_vector("second_residual")
    final_output = get_vector("final_output")

    ffn_details = details["ffn_details"]

    linear1 = ffn_details["linear1_output"][0, target_index].detach()
    activated = ffn_details["activation_output"][0, target_index].detach()
    linear2 = ffn_details["linear2_output"][0, target_index].detach()

    print("\n" + "=" * 75)
    print("              COMPLETE TRANSFORMER BLOCK INVESTIGATION")
    print("=" * 75)

    print("\nTARGET TOKEN POSITION:", target_index)

    # --------------------------------------------------------
    # 1. ORIGINAL INPUT
    # --------------------------------------------------------

    print("\n1. ORIGINAL INPUT REPRESENTATION")
    print("-" * 75)
    print(original)

    # --------------------------------------------------------
    # 2. ATTENTION AND FIRST RESIDUAL
    # --------------------------------------------------------

    print("\n2. ATTENTION OUTPUT")
    print("-" * 75)
    print(attention)

    print("\n3. FIRST RESIDUAL ADDITION")
    print("-" * 75)

    print("Original input:")
    print(original)

    print("\nAttention contribution:")
    print(attention)

    print("\nFirst residual:")
    print(first_residual)

    print("\nVerification:")
    print(original + attention)

    # --------------------------------------------------------
    # 3. FIRST LAYER NORMALIZATION
    # --------------------------------------------------------

    print("\n4. FIRST LAYER NORMALIZATION")
    print("-" * 75)

    print("Before normalization:")
    print(first_residual)

    print("\nAfter normalization:")
    print(first_normalized)

    print("\nNormalization change:")
    print(first_normalized - first_residual)

    # --------------------------------------------------------
    # 4. FEED-FORWARD NETWORK
    # --------------------------------------------------------

    print("\n5. FEED-FORWARD NETWORK")
    print("-" * 75)

    print("\nFFN input:")
    print(first_normalized)

    print("\nFirst Linear Layer:")
    print("Shape:", tuple(linear1.shape))
    print(linear1)

    print("\nGELU Activation:")
    print("Shape:", tuple(activated.shape))
    print(activated)

    print("\nSecond Linear Layer:")
    print("Shape:", tuple(linear2.shape))
    print(linear2)

    print("\nFinal FFN contribution:")
    print(ffn_output)

    # --------------------------------------------------------
    # 5. SECOND RESIDUAL CONNECTION
    # --------------------------------------------------------

    print("\n6. SECOND RESIDUAL CONNECTION")
    print("-" * 75)

    print("Input to FFN:")
    print(first_normalized)

    print("\nFFN contribution:")
    print(ffn_output)

    print("\nSummed representation:")
    print(second_residual)

    print("\nVerification:")
    print(first_normalized + ffn_output)

    print("\nDimension-wise addition:")

    for i in range(first_normalized.shape[0]):

        print(
            f"Dimension {i}: "
            f"{first_normalized[i].item(): .6f} + "
            f"{ffn_output[i].item(): .6f} = "
            f"{second_residual[i].item(): .6f}"
        )

    # --------------------------------------------------------
    # 6. SECOND LAYER NORMALIZATION
    # --------------------------------------------------------

    print("\n7. SECOND LAYER NORMALIZATION")
    print("-" * 75)

    print("Before normalization:")
    print(second_residual)

    print("\nAfter normalization:")
    print(final_output)

    print("\nNormalization change:")
    print(final_output - second_residual)

    # --------------------------------------------------------
    # 7. COMPLETE TRANSFORMATION
    # --------------------------------------------------------

    print("\n8. ORIGINAL VS FINAL REPRESENTATION")
    print("-" * 75)

    print("Original:")
    print(original)

    print("\nFinal:")
    print(final_output)

    total_change = final_output - original

    print("\nTotal numerical change:")
    print(total_change)

    print("\nAbsolute change:")
    print(total_change.abs())

    print("\nMean absolute change:")
    print(total_change.abs().mean().item())

    print("\n" + "=" * 75)
    print("           END OF TRANSFORMER BLOCK INVESTIGATION")
    print("=" * 75)


# ============================================================
# 4. STANDALONE EXPERIMENT
# ============================================================

if __name__ == "__main__":

    torch.manual_seed(42)

    # Configuration
    batch_size = 2
    seq_length = 8
    d_model = 8
    num_heads = 2
    d_ff = 32

    # Synthetic input for testing the architecture
    x = torch.randn(
        batch_size,
        seq_length,
        d_model
    )

    # Create Transformer Block
    transformer = TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff
    )

    transformer.eval()

    # Run experiment
    with torch.no_grad():

        output, details = transformer(x)

        print("\nINPUT SHAPE:", x.shape)
        print("OUTPUT SHAPE:", output.shape)

        print("\nFFN DIMENSION DETAILS:")
        print("Input dimension:", d_model)
        print("Expanded dimension:", d_ff)
        print("Output dimension:", d_model)

        target_index = int(
            input("\nEnter token position to investigate (0-7): ")
        )

        if not 0 <= target_index < seq_length:
            raise ValueError(
                "Target position must be between 0 and 7."
            )

        display_ffn_diagnostics(
            details,
            target_index
        )
