"""Chapter 4: Building a Tiny Transformer -- code from the book, run top to bottom."""



# A Small Task to Learn On


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
def make_batch(size, n=8):
    x = torch.randint(0, 10, (size, n))
    return x, x.flip(1)

x, y = make_batch(3)
print(x)
print(y)


# Putting the Blocks Together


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

def positions(n, d):
    pos = np.arange(n)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angle = pos / 10000 ** (i / d)
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe

class TinyTransformer(nn.Module):
    def __init__(self, vocab=10, d=64, heads=4, layers=2, n=8, use_positions=True):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        pe = torch.tensor(positions(n, d), dtype=torch.float32)
        self.register_buffer("pe", pe if use_positions else torch.zeros(n, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        h = self.embed(x) + self.pe[: x.shape[1]]
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln(h))

torch.manual_seed(0)
model = TinyTransformer()
print(sum(p.numel() for p in model.parameters()))
logits = model(x)
print(logits.shape)
print(logits.argmax(-1))

torch.manual_seed(1)
test_x, test_y = make_batch(1000)

def evaluate(model):
    with torch.no_grad():
        pred = model(test_x).argmax(-1)
    digits = (pred == test_y).float().mean().item()
    whole = (pred == test_y).all(dim=1).float().mean().item()
    return round(digits, 3), round(whole, 3)

print(evaluate(model))


# Training the Model


def train(model, steps=600, show=(25, 50, 75, 100, 200, 400, 600)):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(1, steps + 1):
        x, y = make_batch(64)
        loss = F.cross_entropy(model(x).reshape(-1, 10), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in show:
            print(step, round(loss.item(), 3), evaluate(model))
    return model

torch.manual_seed(0)
model = TinyTransformer()
train(model)

torch.manual_seed(0)
blind = TinyTransformer(use_positions=False)
train(blind)


# Watching Attention at Work


def attention_weights(block, h):
    mha = block.attn
    b, n, d = h.shape
    q, k, v = mha.qkv(block.ln1(h)).chunk(3, dim=-1)
    split = lambda t: t.view(b, n, mha.heads, mha.d_head).transpose(1, 2)
    scores = split(q) @ split(k).transpose(-2, -1) / mha.d_head ** 0.5
    return torch.softmax(scores, dim=-1)

x = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
with torch.no_grad():
    h = model.embed(x) + model.pe[:8]
    maps = []
    for block in model.blocks:
        maps.append(attention_weights(block, h)[0])
        h = block(h)
    print(model(x).argmax(-1))
print(maps[1][0].numpy().round(2))

for layers, d in [(1, 64), (1, 16)]:
    torch.manual_seed(0)
    small = TinyTransformer(d=d, layers=layers)
    opt = torch.optim.Adam(small.parameters(), lr=1e-3)
    for step in range(1, 1001):
        bx, by = make_batch(64)
        loss = F.cross_entropy(small(bx).reshape(-1, 10), by.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0 and evaluate(small)[1] >= 0.99:
            break
    print(layers, d, sum(p.numel() for p in small.parameters()), step, evaluate(small))


# Practice and Review



# What Comes Next
