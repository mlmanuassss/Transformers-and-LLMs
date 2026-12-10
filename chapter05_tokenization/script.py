"""Chapter 5: Tokenization -- code from the book, run top to bottom."""



# From Text to Tokens


import tiktoken

enc = tiktoken.get_encoding("gpt2")
ids = enc.encode("Tokenization turns text into numbers.")
print(ids)
print([enc.decode([i]) for i in ids])

for text in ["cat", " cat", "Cat", " CAT"]:
    print(repr(text), enc.encode(text))


# Characters, Words and Subwords


import urllib.request, re
from collections import Counter

url = ("https://raw.githubusercontent.com/karpathy/"
       "char-rnn/master/data/tinyshakespeare/input.txt")
urllib.request.urlretrieve(url, "shakespeare.txt")
text = open("shakespeare.txt").read()
print(len(text))
print(text[:60])

words = re.findall(r"[a-z]+", text.lower())
chars = sorted(set(text))
print(len(chars), len(words), len(set(words)))

cut = int(len(words) * 0.9)
train_words, test_words = words[:cut], words[cut:]
vocab = set(train_words)
unknown = [w for w in test_words if w not in vocab]
print(len(vocab), len(unknown), round(len(unknown) / len(test_words), 3))
print(Counter(unknown).most_common(4))

counts = Counter(words)
print(sum(1 for w, c in counts.items() if c == 1), counts.most_common(5))


# Byte Pair Encoding Step by Step


corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
splits = {w: list(w) + ["_"] for w in corpus}
for w, parts in splits.items():
    print(w, parts)

def pair_counts(splits, corpus):
    pairs = Counter()
    for w, parts in splits.items():
        for a, b in zip(parts, parts[1:]):
            pairs[(a, b)] += corpus[w]
    return pairs

print(pair_counts(splits, corpus).most_common(4))

def merge(splits, pair):
    a, b = pair
    new = {}
    for w, parts in splits.items():
        out, i = [], 0
        while i < len(parts):
            if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(parts[i])
                i += 1
        new[w] = out
    return new

merges = []
for step in range(8):
    best = pair_counts(splits, corpus).most_common(1)[0][0]
    splits = merge(splits, best)
    merges.append(best)
    print(step + 1, best, splits["newest"], splits["lower"])

def train_bpe(word_counts, n_merges):
    splits = {w: list(w) + ["_"] for w in word_counts}
    merges = []
    for _ in range(n_merges):
        pairs = pair_counts(splits, word_counts)
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        splits = merge(splits, best)
        merges.append(best)
    return merges

def tokenize(word, merges):
    parts = list(word) + ["_"]
    for a, b in merges:
        parts = merge({"w": parts}, (a, b))["w"]
    return parts

train_counts = Counter(train_words)
merges = train_bpe(train_counts, 1000)
print(len(merges))
print(merges[:6])

for w in ["the", "kingdom", "unkindness", "zoomified"]:
    print(w, tokenize(w, merges))

test_counts = Counter(test_words)
for n in (0, 100, 300, 1000):
    total = sum(len(tokenize(w, merges[:n])) * c for w, c in test_counts.items())
    print(n, round(total / len(test_words), 2))


# Real Tokenizers in Practice


for name in ["gpt2", "cl100k_base", "o200k_base"]:
    print(name, tiktoken.get_encoding(name).n_vocab)

new = tiktoken.get_encoding("o200k_base")
sentences = {
    "English": "The weather is lovely today, so let us go for a walk.",
    "Spanish": "Hoy hace un tiempo precioso, así que vamos a dar un paseo.",
    "Hindi": "आज मौसम बहुत सुहावना है, तो चलो टहलने चलते हैं।",
}
for lang, s in sentences.items():
    print(lang, len(enc.encode(s)), len(new.encode(s)))

for t in ["2026", " 12345678", " 3.14159"]:
    print(repr(t), [enc.decode([i]) for i in enc.encode(t)],
          [new.decode([i]) for i in new.encode(t)])

for e in (enc, new):
    print([e.decode([i]) for i in e.encode("How many r's are in strawberry?")])

ids = enc.encode("I love chai ☕")
print(ids)
print([enc.decode([i]) for i in ids])
print(enc.decode(ids))

from transformers import AutoTokenizer

bert = AutoTokenizer.from_pretrained("bert-base-uncased")
print(len(bert), bert.tokenize("Tokenization is unbelievably useful"))


# Practice and Review



# What Comes Next
