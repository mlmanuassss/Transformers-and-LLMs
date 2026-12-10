"""Chapter 3: The Transformer Block -- code from the book, run top to bottom."""



# Many Heads Looking at Once


import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
x = torch.randn(1, 5, 8)            # one sentence, 5 words, 8 numbers each
heads, d = 2, 8
d_head = d // heads
W_q = nn.Linear(d, d, bias=False)
W_k = nn.Linear(d, d, bias=False)
Q = W_q(x).view(1, 5, heads, d_head).transpose(1, 2)
K = W_k(x).view(1, 5, heads, d_head).transpose(1, 2)
print(Q.shape)

scores = Q @ K.transpose(-2, -1) / d_head ** 0.5
weights = torch.softmax(scores, dim=-1)
print(weights[0, 0, 2].detach().numpy().round(2))
print(weights[0, 1, 2].detach().numpy().round(2))

class MultiHeadAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.d_head = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x, causal=False):
        b, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        split = lambda t: t.view(b, n, self.heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=causal)
        return self.out(y.transpose(1, 2).reshape(b, n, d))

mha = MultiHeadAttention(64, 8)
y = mha(torch.randn(32, 10, 64))
print(y.shape, sum(p.numel() for p in mha.parameters()))


# Giving Words a Position


import numpy as np

def positions(n, d):
    pos = np.arange(n)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angle = pos / 10000 ** (i / d)
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe

pe = positions(50, 16)
print(pe.shape, pe.min().round(2), pe.max().round(2))
print(pe[:4, :4].round(2))

sim = pe @ pe[10]
print(sim[[0, 5, 9, 10, 11, 15, 20, 40]].round(1))

rng = np.random.default_rng(1)
sent = "the cat sat on the mat".split()
table = {w: rng.normal(0, 1, 4).round(1) for w in sorted(set(sent))}
X = np.array([table[w] for w in sent])
Wq, Wk, Wv = (rng.normal(0, 0.5, (4, 4)) for _ in range(3))

def self_attention(X):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    s = Q @ K.T / 2
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)) @ V

out = self_attention(X + positions(6, 4))
print(np.allclose(out[0], out[4]))
order = [5, 0, 2, 3, 4, 1]
shuffled = self_attention(X[order] + positions(6, 4))
print(np.allclose(shuffled, out[order]))


# Feed Forward Layers and Normalization


ffn = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64))
print(ffn(torch.randn(32, 10, 64)).shape, sum(p.numel() for p in ffn.parameters()))

v = torch.tensor([[2.0, 4.0, 6.0, 20.0]])
ln = nn.LayerNorm(4)
out = ln(v)
print(out.detach().numpy().round(2), round(out.mean().item(), 3),
      round(out.std(unbiased=False).item(), 3))

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, causal=False):
        x = x + self.attn(self.ln1(x), causal)
        x = x + self.ffn(self.ln2(x))
        return x

torch.manual_seed(0)
block = Block(64, 8)
print(block(torch.randn(32, 10, 64)).shape, sum(p.numel() for p in block.parameters()))

stack = nn.Sequential(*[Block(64, 8) for _ in range(6)])
print(stack(torch.randn(32, 10, 64)).shape, sum(p.numel() for p in stack.parameters()))

torch.manual_seed(0)
x = torch.randn(1, 10, 64)
with_shortcut = block(x)
without = block.ffn(block.ln2(block.attn(block.ln1(x))))
print(round(F.cosine_similarity(x, with_shortcut, dim=-1).mean().item(), 2),
      round(F.cosine_similarity(x, without, dim=-1).mean().item(), 2))


# Encoders, Decoders and Masks


n = 5
mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
print(mask.int())

torch.manual_seed(0)
s = torch.randn(n, n)
s = s.masked_fill(mask, float("-inf"))
print(torch.softmax(s, dim=-1).numpy().round(2))

torch.manual_seed(0)
x = torch.randn(1, 5, 64)
x2 = x.clone()
x2[0, -1] = torch.randn(64)          # change only the last word
a, b = block(x, causal=True), block(x2, causal=True)
print(torch.allclose(a[0, :4], b[0, :4]), torch.allclose(a[0, 4], b[0, 4]))
a, b = block(x), block(x2)
print(torch.allclose(a[0, :4], b[0, :4]))


# Practice and Review



# What Comes Next
