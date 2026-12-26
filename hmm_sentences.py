"""Hidden Markov Model analysis of generated sentences using hmmlearn."""

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from hmmlearn import hmm

DATA_PATH = "data/hmm_sentences.txt"


def load_sentences(path=DATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def preprocess_sentences(sentences):
    all_chars = "".join(sentences)
    chars = sorted(set(all_chars))
    vocab = ["<SOS>", "<EOS>"] + [c for c in chars if c not in ("<SOS>", "<EOS>")]
    char_to_idx = {ch: i for i, ch in enumerate(vocab)}
    idx_to_char = {i: ch for ch, i in char_to_idx.items()}

    sequences = [
        [char_to_idx["<SOS>"]] + [char_to_idx[ch] for ch in s] + [char_to_idx["<EOS>"]]
        for s in sentences
    ]
    return sequences, char_to_idx, idx_to_char, vocab


def prepare_hmm_data(sequences):
    X, lengths = [], []
    for seq in sequences:
        X.extend(seq)
        lengths.append(len(seq))
    return np.array(X).reshape(-1, 1), lengths


def train_and_analyze(X, lengths, n_states, idx_to_char, out_png):
    model = hmm.CategoricalHMM(n_components=n_states, random_state=42, n_iter=100)
    model.fit(X, lengths)

    print(f"\n{'=' * 50}\nEMISSION PROBABILITIES — {n_states} STATES\n{'=' * 50}")
    for state in range(n_states):
        top_idx = np.argsort(model.emissionprob_[state])[-10:][::-1]
        print(f"\nState {state}:")
        for idx in top_idx:
            prob = model.emissionprob_[state, idx]
            if prob > 0.01:
                print(f"  {repr(idx_to_char[idx])}: {prob:.4f}")

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        model.transmat_,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        xticklabels=range(n_states),
        yticklabels=range(n_states),
    )
    plt.title(f"Transition Probability Matrix — {n_states} States")
    plt.xlabel("To State")
    plt.ylabel("From State")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

    print(f"\nGenerated sentences ({n_states} states):")
    for _ in range(3):
        X_gen, _ = model.sample(n_samples=50)
        chars = [idx_to_char[i[0]] for i in X_gen]
        if "<EOS>" in chars:
            chars = chars[1:chars.index("<EOS>")]
        else:
            chars = chars[1:]
        print(" ", "".join(chars))

    return model


if __name__ == "__main__":
    sentences = load_sentences()
    print(f"Loaded {len(sentences)} sentences")

    sequences, char_to_idx, idx_to_char, vocab = preprocess_sentences(sentences)
    print(f"Vocabulary size: {len(vocab)}")

    X, lengths = prepare_hmm_data(sequences)
    print(f"Total observations: {len(X)} | Sequences: {len(lengths)}")

    train_and_analyze(X, lengths, 5, idx_to_char, "assets/transition_5_states.png")
    train_and_analyze(X, lengths, 10, idx_to_char, "assets/transition_10_states.png")