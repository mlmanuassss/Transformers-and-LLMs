"""Chapter 9: GPT and the Decoder Family -- code from the book, run top to bottom."""



# Predicting the Next Token


import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tok("The capital of France is", return_tensors="pt").input_ids
with torch.no_grad():
    logits = gpt2(ids).logits
print(ids.shape, logits.shape)
probs = logits[0, -1].softmax(-1)
top = probs.topk(5)
for p, i in zip(top.values, top.indices):
    print(repr(tok.decode(int(i))), round(p.item(), 3))

ids = tok("The capital of France is", return_tensors="pt").input_ids
for step in range(12):
    with torch.no_grad():
        next_id = gpt2(ids).logits[0, -1].argmax()
    ids = torch.cat([ids, next_id.view(1, 1)], dim=1)
print(tok.decode(ids[0]))


# Causal Attention


text = "The cat sat on the mat and fell asleep."
ids = tok(text, return_tensors="pt").input_ids
inputs, targets = ids[0, :-1], ids[0, 1:]
pairs = zip(tok.convert_ids_to_tokens(inputs), tok.convert_ids_to_tokens(targets))
for a, b in pairs:
    print(f"{a:>8} -> {b}")

import torch.nn.functional as F

with torch.no_grad():
    out = gpt2(ids, labels=ids)
manual = F.cross_entropy(out.logits[0, :-1], ids[0, 1:])
print(round(out.loss.item(), 4), round(manual.item(), 4))
print(round(torch.exp(out.loss).item(), 1))

def perplexity(model, text):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        return torch.exp(model(ids, labels=ids).loss).item()

for t in ["The cat sat on the mat and fell asleep.",
          "Mat the asleep on fell cat and sat the.",
          "The cat sat on the mat and fell purple."]:
    print(round(perplexity(gpt2, t), 1), t)

att_model = AutoModelForCausalLM.from_pretrained("gpt2",
                                                 attn_implementation="eager")
ids = tok("the cat sat on the mat because it was tired",
          return_tensors="pt").input_ids
with torch.no_grad():
    att = att_model(ids, output_attentions=True).attentions
A = torch.stack([a[0] for a in att])
print(A.shape)
print(A[0, 0, 3].round(decimals=2))
print(torch.triu(A, diagonal=1).abs().max().item())

toks = tok.convert_ids_to_tokens(ids[0])
it, cat = toks.index("Ġit"), toks.index("Ġcat")
link = A[:, :, it, cat]
l, h = divmod(link.argmax().item(), 12)
print(l + 1, h + 1, round(link.max().item(), 2))


# From GPT to Today's Large Language Models


cfg = gpt2.config
print(cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.n_ctx, cfg.vocab_size)
print(sum(p.numel() for p in gpt2.parameters()))
print(gpt2.lm_head.weight.data_ptr() == gpt2.transformer.wte.weight.data_ptr())


# Why Scale Changed Everything


passage = ("Every morning the baker opened her small shop before the sun "
           "came up. She lit the old oven, mixed flour with water and salt, "
           "and shaped the dough into long loaves. By seven o'clock a queue "
           "had formed outside, because people in the town knew that the "
           "first bread of the day was always the best.")
for name in ["distilgpt2", "gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]:
    m = AutoModelForCausalLM.from_pretrained(name).eval()
    n = sum(p.numel() for p in m.parameters())
    print(name, n, round(perplexity(m, passage), 1))


# Practice and Review



# What Comes Next
