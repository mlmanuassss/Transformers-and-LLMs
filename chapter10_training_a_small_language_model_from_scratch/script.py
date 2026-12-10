"""Chapter 10: Training a Small Language Model from Scratch -- code from the book, run top to bottom."""



# Preparing the Text


import urllib.request

url = "https://www.gutenberg.org/cache/epub/1661/pg1661.txt"
raw = urllib.request.urlopen(url).read().decode("utf-8")
print(len(raw))
print(raw[:64])

start = raw.index("*** START OF THE PROJECT GUTENBERG EBOOK")
end = raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")
text = raw[raw.index("\n", start) + 1:end].strip()
text = text.replace("\r\n", "\n")
print(len(text))
print(text[1000:1250])

chars = sorted(set(text))
print(len(chars))
print("".join(chars))

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
print(encode("Holmes"))
print(decode(encode("Holmes")))

import torch

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(data.shape, len(train_data), len(val_data))

torch.manual_seed(1337)
block_size, batch_size = 128, 32

def get_batch(split):
    d = train_data if split == "train" else val_data
    starts = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[s:s + block_size] for s in starts])
    y = torch.stack([d[s + 1:s + block_size + 1] for s in starts])
    return x, y

x, y = get_batch("train")
print(x.shape, y.shape)
print(repr(decode(x[0, :24].tolist())))
print(repr(decode(y[0, :24].tolist())))


# Building a Mini GPT


import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, self.heads, C // self.heads).transpose(1, 2)
                   for t in (q, k, v)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x))

class MiniGPT(nn.Module):
    def __init__(self, vocab, d=128, heads=4, layers=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block_size, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T))
        logits = self.head(self.ln(self.blocks(x)))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))
        return logits, loss

import math

model = MiniGPT(len(chars))
print(sum(p.numel() for p in model.parameters()))
_, loss = model(x, y)
print(round(loss.item(), 3), round(math.log(len(chars)), 3))

count = lambda m: sum(p.numel() for p in m.parameters())
print(count(model.tok), count(model.pos), count(model.blocks), count(model.head))
b = model.blocks[0]
print(count(b.qkv), count(b.proj), count(b.mlp), count(b.ln1) + count(b.ln2))

@torch.no_grad()
def generate(model, prompt, n):
    model.eval()
    idx = torch.tensor([encode(prompt)])
    for _ in range(n):
        logits, _ = model(idx[:, -block_size:])
        probs = logits[0, -1].softmax(-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    model.train()
    return decode(idx[0].tolist())

torch.manual_seed(0)
print(repr(generate(model, "Holmes", 60)))


# The Training Loop


@torch.no_grad()
def estimate_loss(model, iters=20):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = [model(*get_batch(split))[1].item() for _ in range(iters)]
        out[split] = sum(losses) / iters
    model.train()
    return out

import time

opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
history, samples = [], {}
start = time.time()
for step in range(3001):
    if step % 250 == 0:
        L = estimate_loss(model)
        history.append((step, L["train"], L["val"]))
        print(step, round(L["train"], 3), round(L["val"], 3), round(time.time() - start))
        if step in (0, 250, 500, 1000, 2000, 3000):
            torch.manual_seed(0)
            samples[step] = generate(model, "Holmes", 80)
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    opt.zero_grad()
    loss.backward()
    opt.step()

for step in (0, 250, 1000, 3000):
    print(step, repr(samples[step][:60]))


# Reading What the Model Writes


torch.manual_seed(42)
print(generate(model, "Holmes", 400))

p = model(torch.tensor([encode("Sherlock Holm")]))[0][0, -1].softmax(-1)
top = p.topk(3)
print([(itos[int(i)], round(v.item(), 3)) for v, i in zip(top.values, top.indices)])
p = model(torch.tensor([encode("I think that ")]))[0][0, -1].softmax(-1)
top = p.topk(5)
print([(itos[int(i)], round(v.item(), 3)) for v, i in zip(top.values, top.indices)])

torch.manual_seed(42)
sample = generate(model, "Holmes", 2000)
words = sample.split()
real = set(text.split())
print(len(words), round(sum(w in real for w in words) / len(words), 3))
chunks = [sample[i:i + 30] for i in range(0, len(sample) - 30, 30)]
print(len(chunks), sum(c in text for c in chunks))


# Practice and Review



# What Comes Next
