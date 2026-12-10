"""Chapter 2: Attention from Scratch -- code from the book, run top to bottom."""



# Queries, Keys and Values


import numpy as np

rng = np.random.default_rng(1)
words = "the cat sat on the mat".split()

table = {w: rng.normal(0, 1, 4).round(1) for w in sorted(set(words))}
X = np.array([table[w] for w in words])
print(X)

d = 4
W_q = rng.normal(0, 0.5, (d, d))
W_k = rng.normal(0, 0.5, (d, d))
W_v = rng.normal(0, 0.5, (d, d))
Q = X @ W_q
K = X @ W_k
V = X @ W_v
print(Q.shape, K.shape, V.shape)


# Scores, Softmax and Weighted Sums


q = Q[1]                      # the question asked by "cat"
scores = K @ q
print(np.round(scores, 2))

def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()

weights = softmax(scores)
print(np.round(weights, 2), round(weights.sum(), 6))

out = weights @ V
print(np.round(out, 2))

big = np.array([1000.0, 999.0, 990.0])
with np.errstate(all="ignore"):
    print(np.exp(big) / np.exp(big).sum())
print(np.round(softmax(big), 4))

for dim in (4, 64, 512):
    a = rng.normal(0, 1, (10000, dim))
    b = rng.normal(0, 1, (10000, dim))
    dots = (a * b).sum(axis=1)
    print(dim, round(dots.std(), 1), round(np.sqrt(dim), 1))

dim = 512
k = rng.normal(0, 1, (6, dim))
q2 = rng.normal(0, 1, dim)
raw = k @ q2
print(np.round(softmax(raw), 3))
print(np.round(softmax(raw / np.sqrt(dim)), 3))


# Self Attention in NumPy


def self_attention(X, W_q, W_k, W_v):
    Q, K, V = X @ W_q, X @ W_k, X @ W_v
    scores = Q @ K.T / np.sqrt(K.shape[1])
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights = e / e.sum(axis=1, keepdims=True)
    return weights @ V, weights

out, A = self_attention(X, W_q, W_k, W_v)
print(out.shape, A.shape)

print(np.round(A, 2))
print(A.sum(axis=1))

order = [5, 0, 2, 3, 4, 1]
out_shuffled, _ = self_attention(X[order], W_q, W_k, W_v)
print(np.allclose(out_shuffled, out[order]))


# Scaled Dot Product Attention in PyTorch


import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)

    def forward(self, x):
        Q, K, V = self.q(x), self.k(x), self.v(x)
        scores = Q @ K.transpose(-2, -1) / K.shape[-1] ** 0.5
        weights = torch.softmax(scores, dim=-1)
        return weights @ V, weights

attn = SelfAttention(4)
with torch.no_grad():
    attn.q.weight.copy_(torch.tensor(W_q.T))
    attn.k.weight.copy_(torch.tensor(W_k.T))
    attn.v.weight.copy_(torch.tensor(W_v.T))

x = torch.tensor(X, dtype=torch.float32)
out_t, A_t = attn(x)
print((out_t - torch.tensor(out)).abs().max().item())

Qt, Kt, Vt = attn.q(x), attn.k(x), attn.v(x)
built_in = F.scaled_dot_product_attention(Qt, Kt, Vt)
print(torch.allclose(built_in, out_t, atol=1e-6))

torch.manual_seed(0)
batch = torch.randn(32, 10, 64)
layer = SelfAttention(64)
y, w = layer(batch)
print(y.shape, w.shape)
print(sum(p.numel() for p in layer.parameters()))


# Practice and Review



# What Comes Next
