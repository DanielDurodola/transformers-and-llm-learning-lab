import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

MODELS = {
    "BERT": "bert-base-uncased",
    "GPT-2": "gpt2",
    "RoBERTa": "roberta-base"
}

SCIENTIFIC_TEXTS = [
    "The gravitational interaction between two celestial bodies depends on their masses.",
    "Quantum mechanics describes the probabilistic behaviour of microscopic physical systems.",
    "The Schrödinger equation governs the time evolution of a quantum mechanical wavefunction.",
    "General relativity explains gravity through the curvature of spacetime.",
    "Neural networks learn complex patterns through the optimisation of adjustable parameters.",
    "The Fourier transform decomposes a signal into its constituent frequencies.",
    "Particle accelerators investigate fundamental interactions between elementary particles.",
    "Numerical integration is essential for solving complex differential equations."
]


def load_tokenizers():
    tokenizers = {}

    for name, checkpoint in MODELS.items():
        tokenizers[name] = AutoTokenizer.from_pretrained(checkpoint)

    return tokenizers


def analyse_tokenization(tokenizers):
    records = []

    for sentence_number, sentence in enumerate(SCIENTIFIC_TEXTS, start=1):

        for model_name, tokenizer in tokenizers.items():

            tokens = tokenizer.tokenize(sentence)

            token_ids = tokenizer.convert_tokens_to_ids(tokens)

            records.append({
                "Sentence": sentence_number,
                "Model": model_name,
                "Original Text": sentence,
                "Token Count": len(tokens),
                "Tokens": " | ".join(tokens),
                "Token IDs": " | ".join(map(str, token_ids))
            })

    return pd.DataFrame(records)


def plot_token_comparison(data):
    summary = data.groupby("Model")["Token Count"].mean()

    plt.figure(figsize=(9, 6))

    summary.plot(kind="bar")

    plt.title("Average Token Count Across Scientific Texts")
    plt.xlabel("Tokenizer")
    plt.ylabel("Average Number of Tokens")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig("tokenizer_comparison.png", dpi=300)
    plt.show()


def main():
    print("Loading pretrained tokenizers...")

    tokenizers = load_tokenizers()

    print("Analysing scientific sentences...")

    results = analyse_tokenization(tokenizers)

    results.to_csv("tokenization_results.csv", index=False)

    print("\nTOKENIZATION RESULTS\n")

    for model_name in MODELS:

        subset = results[results["Model"] == model_name]

        print(f"\n{model_name}")
        print("-" * 40)

        for _, row in subset.iterrows():

            print(f"\nSentence {row['Sentence']}")
            print(f"Text: {row['Original Text']}")
            print(f"Tokens: {row['Tokens']}")
            print(f"Token count: {row['Token Count']}")

    print("\nAVERAGE TOKEN COUNTS")

    print(results.groupby("Model")["Token Count"].mean())

    plot_token_comparison(results)

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
