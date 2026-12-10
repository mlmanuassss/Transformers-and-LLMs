"""Chapter 1: The Problem with Sequences -- code from the book, run top to bottom."""



# Why Language Is Hard for Machines


from collections import Counter

first = "dog bites man".split()
second = "man bites dog".split()
print(Counter(first))
print(Counter(first) == Counter(second))

sentences = ["stop",
             "the cat sat on the mat",
             "the keys that i left on the kitchen table yesterday are missing"]
for s in sentences:
    print(len(s.split()), s)


# Turning Words into Numbers


corpus = ["the cat sat on the mat",
          "the dog sat on the rug",
          "the cat chased the dog"]
words = ["<pad>"] + sorted(set(" ".join(corpus).split()))
word_to_id = {w: i for i, w in enumerate(words)}
print(words)
print(word_to_id["cat"], word_to_id["the"])

ids = [word_to_id[w] for w in "the cat chased the dog".split()]
print(ids)

import numpy as np

one_hot = np.eye(len(words), dtype=int)[ids]
print(one_hot)

cat = np.eye(len(words))[word_to_id["cat"]]
dog = np.eye(len(words))[word_to_id["dog"]]
mat = np.eye(len(words))[word_to_id["mat"]]
print(cat @ dog, cat @ mat)

batch = [[word_to_id[w] for w in s.split()] for s in corpus]
longest = max(len(s) for s in batch)
padded = [s + [0] * (longest - len(s)) for s in batch]
for row in padded:
    print(row)


# How Recurrent Networks Forget


rng = np.random.default_rng(0)
W_x = rng.normal(0, 0.5, (4, len(words)))
W_h = rng.normal(0, 0.5, (4, 4))

h = np.zeros(4)
for word in "the cat chased the dog".split():
    x = np.eye(len(words))[word_to_id[word]]
    h = np.tanh(W_x @ x + W_h @ h)
    print(f"{word:7s}", np.round(h, 2))

import torch
import torch.nn as nn

def first_word_pull(layer, length, size=8):
    x = torch.randn(1, length, size, requires_grad=True)
    out, _ = layer(x)
    out[0, -1].sum().backward()
    return x.grad[0, 0].norm().item()

torch.manual_seed(0)
rnn = nn.RNN(input_size=8, hidden_size=32, batch_first=True)
for length in (2, 5, 10, 20, 40):
    print(length, f"{first_word_pull(rnn, length):.2e}")

torch.manual_seed(0)
lstm = nn.LSTM(input_size=8, hidden_size=32, batch_first=True)
with torch.no_grad():
    lstm.bias_ih_l0[32:64] = 4.0      # hold the keep gate open
for length in (2, 5, 10, 20, 40):
    print(length, f"{first_word_pull(lstm, length):.2e}")


# The Idea of Attention


sentence = "the keys that i left on the table are missing".split()
meaning = {"keys": [1, 1, 0], "table": [1, 0, 0], "left": [0, 0, 1],
           "are": [0, 1, 1], "missing": [0, 0, 1], "i": [0, 0, 0]}
vectors = np.array([meaning.get(w, [0, 0, 0]) for w in sentence], dtype=float)
print(vectors.shape)

query = np.array([2, 2, 0])
scores = vectors @ query
weights = np.exp(scores) / np.exp(scores).sum()
for w, s, a in zip(sentence, scores, weights):
    print(f"{w:8s} {s:4.0f} {a:.2f}")

summary = weights @ vectors
print(np.round(summary, 2))


# Practice and Review



# What Comes Next
