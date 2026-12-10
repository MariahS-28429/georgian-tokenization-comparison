
import pandas as pd
import matplotlib.pyplot as plt

# Load results
results = pd.read_csv("Project/tokenizer_results.csv")

# Shorter labels for charts
labels = ["mBERT", "XLM-R"]

# Consistent chart formatting
def format_chart(title, ylabel):
    plt.figure(figsize=(8, 5))
    plt.title(title, fontsize=16, pad=15)
    plt.ylabel(ylabel, fontsize=12)
    plt.xlabel("Tokenizer", fontsize=12)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(axis="y", alpha=0.25)
    plt.gca().set_axisbelow(True)


# CHART 1: Average tokens per sentence
def plot_tokens_per_sentence():
    values = results["Average Tokens per Sentence"]

    format_chart(
        "Average Tokens per Georgian Sentence",
        "Average Number of Tokens"
    )

    bars = plt.bar(labels, values, width=0.5)

    plt.bar_label(bars, fmt="%.2f", padding=4)
    plt.ylim(0, max(values) * 1.2)

    plt.tight_layout()
    plt.show()
    plt.close()


# CHART 2: Percentage of words split
def plot_words_split():
    values = results["Words Split (%)"]

    format_chart(
        "Percentage of Words Split into Subwords",
        "Percentage of Words (%)"
    )

    bars = plt.bar(labels, values, width=0.5)

    plt.bar_label(bars, fmt="%.2f%%", padding=4)
    plt.ylim(0, 100)

    plt.tight_layout()
    plt.show()
    plt.close()


# CHART 3: Average tokens per word
def plot_tokens_per_word():
    values = results["Average Tokens per Word"]

    format_chart(
        "Average Tokens per Georgian Word",
        "Average Number of Tokens"
    )

    bars = plt.bar(labels, values, width=0.5)

    plt.bar_label(bars, fmt="%.2f", padding=4)
    plt.ylim(0, max(values) * 1.2)

    plt.tight_layout()
    plt.show()
    plt.close()


# CHART 4: Unique tokens observed
def plot_unique_tokens():
    values = results["Unique Tokens"]

    format_chart(
        "Unique Tokens Observed in Georgian Dataset",
        "Number of Unique Tokens"
    )

    bars = plt.bar(labels, values, width=0.5)

    plt.bar_label(bars, fmt="%.0f", padding=4)
    plt.ylim(0, max(values) * 1.2)

    plt.tight_layout()
    plt.show()
    plt.close()


# Generate all charts
if __name__ == "__main__":
    plot_tokens_per_sentence()
    plot_words_split()
    plot_tokens_per_word()
    plot_unique_tokens()

