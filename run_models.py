import pandas as pd
from transformers import AutoTokenizer

tokenizers = {
    "mBERT (WordPiece)": AutoTokenizer.from_pretrained(
        "bert-base-multilingual-cased",
        use_fast=True
    ),
    "XLM-R (SentencePiece)": AutoTokenizer.from_pretrained(
        "xlm-roberta-base",
        use_fast=True
    )
}

def run_models(sentences, tokenizers):
    results = []

    for name, tokenizer in tokenizers.items():
        total_tokens = 0
        total_words = 0
        split_words = 0
        word_token_total = 0
        sentence_token_counts = []
        unique_tokens = set()

        for sentence in sentences:
            
            encoded = tokenizer(
                sentence,
                add_special_tokens=False
            )

            token_ids = encoded["input_ids"]
            sentence_token_counts.append(len(token_ids))

            total_tokens += len(token_ids)
            unique_tokens.update(token_ids)

            
            words = sentence.split()

            word_encoding = tokenizer(
                words,
                is_split_into_words=True,
                add_special_tokens=False
            )

            word_ids = word_encoding.word_ids()

            word_counts = {}

            for word_id in word_ids:
                if word_id is not None:
                    word_counts[word_id] = word_counts.get(word_id, 0) + 1

            total_words += len(words)
            split_words += sum(
                1 for count in word_counts.values() if count > 1
            )

            word_token_total += sum(word_counts.values())

        results.append({
            "Tokenizer": name,
            "Average Tokens per Sentence": (
                sum(sentence_token_counts) / len(sentence_token_counts)
            ),
            "Average Tokens per Word": (
                word_token_total / total_words
            ),
            "Words Split (%)": (
                split_words / total_words * 100
            ),
            "Unique Tokens": len(unique_tokens)
        })

    results_df = pd.DataFrame(results)

    return results_df

def test_models(sentences, tokenizers):
    for name, tokenizer in tokenizers.items():
        print(f"\n--- {name} ---")

        for sentence in sentences[:3]:
            encoded = tokenizer(
                sentence,
                add_special_tokens=False
            )

            tokens = tokenizer.convert_ids_to_tokens(
                encoded["input_ids"]
            )

            print("\nOriginal:", sentence)
            print("Tokens:", tokens)
            print("Token count:", len(tokens))

sample_data = pd.read_csv("Project/georgian_sample.csv")
samples = sample_data["text"].tolist()
test_models(samples, tokenizers)
run_models(samples, tokenizers).to_csv("Project/sample_tokenizer_results.csv", index=False)

data = pd.read_csv("Project/georgian.csv")
sentences = data["text"].tolist()
run_models(sentences, tokenizers).to_csv("Project/tokenizer_results.csv", index=False)


