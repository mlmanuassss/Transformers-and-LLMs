"""Chapter 6: Embeddings: From Words to Context -- code from the book, run top to bottom."""



# Words as Points in Space


import torch
import torch.nn.functional as F
import tiktoken
from transformers import GPT2Model

gpt2 = GPT2Model.from_pretrained("gpt2")
table = gpt2.wte.weight.detach()
print(table.shape)

enc = tiktoken.get_encoding("gpt2")
def vec(token):
    return table[enc.encode(token)[0]]

def similarity(a, b):
    return round(F.cosine_similarity(vec(a), vec(b), dim=0).item(), 2)

for other in [" Cat", " CAT", " dog", " table"]:
    print(repr(other), similarity(" cat", other))

import gensim.downloader as api

glove = api.load("glove-wiki-gigaword-50")
print(len(glove.index_to_key), glove["tea"][:4])

for w in ["tea", "monday", "happy"]:
    print(w, [n for n, s in glove.most_similar(w, topn=4)])

import numpy as np

words = ["cat", "dog", "horse", "rabbit", "rice", "bread", "cheese", "soup",
         "india", "france", "japan", "brazil", "doctor", "teacher", "nurse", "lawyer"]
X = np.array([glove[w] for w in words])
X = X - X.mean(axis=0)
U, S, Vt = np.linalg.svd(X, full_matrices=False)
xy = X @ Vt[:2].T
print(xy.shape, xy[0].round(2), xy[8].round(2))


# Learning Embeddings from Context


import re, urllib.request
from collections import Counter

url = ("https://raw.githubusercontent.com/karpathy/"
       "char-rnn/master/data/tinyshakespeare/input.txt")
urllib.request.urlretrieve(url, "shakespeare.txt")
words_all = re.findall(r"[a-z]+", open("shakespeare.txt").read().lower())
counts = Counter(words_all)
vocab = [w for w, c in counts.most_common(3000)]
idx = {w: i for i, w in enumerate(vocab)}
ids = torch.tensor([idx[w] for w in words_all if w in idx])
print(len(vocab), len(ids))

centers, contexts = [], []
for off in [-2, -1, 1, 2]:
    centers.append(ids[max(0, -off): len(ids) - max(0, off)])
    contexts.append(ids[max(0, off): len(ids) - max(0, -off)])
centers, contexts = torch.cat(centers), torch.cat(contexts)
print(len(centers), vocab[centers[0]], vocab[contexts[0]])

import torch.nn as nn

class SkipGram(nn.Module):
    def __init__(self, n, d=50):
        super().__init__()
        self.inp = nn.Embedding(n, d)
        self.out = nn.Embedding(n, d)
        nn.init.normal_(self.inp.weight, 0, 0.1)
        nn.init.normal_(self.out.weight, 0, 0.1)

    def forward(self, c, o, neg):
        v = self.inp(c)
        pos = (v * self.out(o)).sum(-1)
        negs = (v.unsqueeze(1) * self.out(neg)).sum(-1)
        return -(F.logsigmoid(pos).mean() + F.logsigmoid(-negs).sum(1).mean())

torch.manual_seed(0)
model = SkipGram(len(vocab))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
freq = torch.tensor([counts[w] for w in vocab], dtype=torch.float) ** 0.75
for epoch in range(10):
    perm = torch.randperm(len(centers))
    for k in range(0, len(perm), 1024):
        b = perm[k:k + 1024]
        neg = torch.multinomial(freq, len(b) * 5, replacement=True).view(len(b), 5)
        loss = model(centers[b], contexts[b], neg)
        opt.zero_grad()
        loss.backward()
        opt.step()
print(round(loss.item(), 3))

E = F.normalize(model.inp.weight.detach(), dim=1)
def nearest(w, k=5):
    scores = E @ E[idx[w]]
    return [vocab[i] for i in scores.topk(k + 1).indices[1:]]

for w in ["king", "father", "night", "thou"]:
    print(w, nearest(w))

for pos, neg in [(["king", "woman"], ["man"]),
                 (["paris", "italy"], ["france"]),
                 (["walked", "swim"], ["walk"])]:
    best = glove.most_similar(positive=pos, negative=neg, topn=3)
    print([(w, round(s, 2)) for w, s in best])


# One Word, Many Meanings


print([n for n, s in glove.most_similar("bank", topn=6)])

from transformers import AutoTokenizer, AutoModel

bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
bert = AutoModel.from_pretrained("bert-base-uncased")

def word_vector(sentence, word):
    batch = bert_tok(sentence, return_tensors="pt")
    with torch.no_grad():
        hidden = bert(**batch).last_hidden_state[0]
    tokens = bert_tok.convert_ids_to_tokens(batch["input_ids"][0])
    return hidden[tokens.index(word)]

river = ["we sat on the bank of the river",
         "the fisherman sat on the river bank",
         "grass grew along the bank of the stream",
         "the canoe was pulled up onto the bank"]
money = ["she opened an account at the bank",
         "the bank raised its interest rates",
         "i deposited my salary at the bank",
         "the bank approved my loan"]
V = torch.stack([word_vector(s, "bank") for s in river + money])
sims = F.cosine_similarity(V.unsqueeze(1), V.unsqueeze(0), dim=-1)
print(sims.numpy().round(2))

same = (sims[:4, :4].sum() + sims[4:, 4:].sum() - 8) / 24
across = sims[:4, 4:].mean()
print(round(same.item(), 2), round(across.item(), 2))


# Sentence Embeddings and Similarity


from sentence_transformers import SentenceTransformer

st = SentenceTransformer("all-MiniLM-L6-v2")
docs = ["How do I make a good cup of tea?",
        "Steps for brewing tea at home",
        "What is the capital of France?",
        "Paris is the largest city in France",
        "My cat sleeps all afternoon"]
emb = st.encode(docs, normalize_embeddings=True)
print(emb.shape)
print((emb @ emb.T).round(2))

query = st.encode(["best way to brew tea"], normalize_embeddings=True)[0]
scores = emb @ query
for i in scores.argsort()[::-1]:
    print(round(float(scores[i]), 2), docs[i])


# Practice and Review



# What Comes Next
