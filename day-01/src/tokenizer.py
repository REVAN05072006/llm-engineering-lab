
import tiktoken


class Tokenizer:
    def __init__(self, encoding_name="cl100k_base"):
        self.encoder = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        return self.encoder.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        return self.encoder.decode(token_ids)

    @property
    def vocab_size(self) -> int:
        return self.encoder.n_vocab

    def display_tokens(self, token_ids: list[int]) -> None:
        print("\nTokenisation Breakdown")
        print("-" * 45)
        print(f"{'Token':<20} {'Token ID':<12}")
        print("-" * 45)

        for token_id in token_ids:
            token = self.encoder.decode([token_id])
            print(f"{repr(token):<20} {token_id:<12}")

        print("-" * 45)


def main():
    tokenizer = Tokenizer()

    print("=" * 50)
    print("             INTERACTIVE TOKENIZER")
    print("=" * 50)
    print("Encoding: cl100k_base")
    print("Type 'exit' to quit.")

    while True:
        sentence = input("\nEnter a sentence: ")

        if sentence.lower().strip() == "exit":
            print("\nExiting tokenizer. Goodbye!")
            break

        if not sentence.strip():
            print("Please enter some text.")
            continue

        # Convert input text into token IDs
        token_ids = tokenizer.encode(sentence)

        # Display original input
        print("\nOriginal text:", repr(sentence))

        # Display individual token-to-ID mapping
        tokenizer.display_tokens(token_ids)

        # Display token statistics
        print("\nStatistics")
        print("-" * 30)
        print("Number of tokens:", len(token_ids))
        print("Vocabulary size:", tokenizer.vocab_size)

        # Decode token IDs back into text
        decoded_text = tokenizer.decode(token_ids)

        print("\nDecoded text:", decoded_text)

        # Verify reconstruction
        print("Reconstruction successful:", decoded_text == sentence)


if __name__ == "__main__":
    main()
