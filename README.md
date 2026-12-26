# HMM Sentence Modeling

Trains Hidden Markov Models (5 and 10 hidden states) on 1,000 generated sentences using `hmmlearn` to inspect emission probabilities, transition matrices, and generated text.

## Features

- Character-level tokenization with `<SOS>` / `<EOS>` markers
- Categorical HMM training (5 and 10 states)
- Emission probability inspection and transition matrix heatmaps
- Sentence generation from trained models

## Data

`data/hmm_sentences.txt` — 1,000 synthetic sentences generated from a simplified context-free grammar (~80 KB).

## Run

```bash
pip install -r requirements.txt
python hmm_sentences.py