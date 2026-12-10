"""Chapter 7: BERT and the Encoder Family -- code from the book, run top to bottom."""



# Reading in Both Directions


import torch
from transformers import pipeline

fill = pipeline("fill-mask", model="bert-base-uncased")
for r in fill("I went to the [MASK] to deposit my salary.", top_k=5):
    print(r["token_str"], round(r["score"], 3))

from transformers import AutoTokenizer, AutoModelForCausalLM

gtok = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
ids = gtok("I went to the", return_tensors="pt").input_ids
with torch.no_grad():
    probs = gpt2(ids).logits[0, -1].softmax(-1)
top = probs.topk(5)
for p, i in zip(top.values, top.indices):
    print(repr(gtok.decode(int(i))), round(p.item(), 3))

for s in ["The [MASK] was full of fish.", "The [MASK] was full of money.",
          "The [MASK] was full of students."]:
    print(s, [r["token_str"] for r in fill(s, top_k=4)])


# Masked Language Modelling


from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
torch.manual_seed(0)

def mask_tokens(ids, p=0.15):
    ids = ids.clone()
    labels = torch.full_like(ids, -100)
    chosen = torch.rand(ids.shape) < p
    labels[chosen] = ids[chosen]
    roll = torch.rand(ids.shape)
    ids[chosen & (roll < 0.8)] = tok.mask_token_id
    swap = chosen & (roll >= 0.8) & (roll < 0.9)
    ids[swap] = torch.randint(1000, len(tok), (int(swap.sum()),))
    return ids, labels

text = ("the quick brown fox jumps over the lazy dog while "
        "the old cat sleeps quietly in the warm afternoon sun")
ids = torch.tensor(tok(text, add_special_tokens=False).input_ids)
masked, labels = mask_tokens(ids)
shown = tok.convert_ids_to_tokens(masked)
print(shown[:10]); print(shown[10:])
print({i: tok.convert_ids_to_tokens(int(l)) for i, l in enumerate(labels) if l != -100})

big = torch.randint(1000, 30000, (100000,))
m, l = mask_tokens(big)
chosen = l != -100
print(round(chosen.float().mean().item(), 3),
      round((m[chosen] == tok.mask_token_id).float().mean().item(), 3),
      round((m[chosen] == big[chosen]).float().mean().item(), 3))

from transformers import AutoModelForMaskedLM

mlm = AutoModelForMaskedLM.from_pretrained("bert-base-uncased")
batch = tok("Paris is the [MASK] of France.", return_tensors="pt")
with torch.no_grad():
    logits = mlm(**batch).logits
pos = (batch.input_ids[0] == tok.mask_token_id).nonzero().item()
p = logits[0, pos].softmax(-1).topk(3)
print(pos, [(tok.decode(int(i)), round(v.item(), 3))
           for v, i in zip(p.values, p.indices)])


# Inside BERT


pair = tok("The cat sat on the mat.", "It was very tired.")
shown = tok.convert_ids_to_tokens(pair["input_ids"])
print(shown[:9]); print(shown[9:])
print(pair["token_type_ids"])
print(pair["attention_mask"])

from transformers import AutoModel

bert = AutoModel.from_pretrained("bert-base-uncased")
cfg = bert.config
print(cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size)
count = lambda m: sum(p.numel() for p in m.parameters())
print(count(bert), count(bert.embeddings),
      count(bert.encoder.layer[0]), count(bert.pooler))
print(count(bert.embeddings.word_embeddings))

bert = AutoModel.from_pretrained("bert-base-uncased", attn_implementation="eager")
batch = tok("the cat sat on the mat because it was tired", return_tensors="pt")
with torch.no_grad():
    att = bert(**batch, output_attentions=True).attentions
A = torch.stack([a[0] for a in att])
t = tok.convert_ids_to_tokens(batch.input_ids[0])
link = A[:, :, t.index("it"), t.index("cat")]
layer, head = divmod(link.argmax().item(), 12)
print(A.shape, layer + 1, head + 1, round(link.max().item(), 2),
      round(A[layer, head, t.index("it"), t.index("mat")].item(), 3))


# The Encoder Family after BERT


from transformers import AutoConfig

names = ["bert-base-uncased", "bert-large-uncased", "distilbert-base-uncased",
         "roberta-base", "albert-base-v2", "google/electra-base-discriminator",
         "microsoft/deberta-v3-base", "answerdotai/ModernBERT-base"]
for name in names:
    cfg = AutoConfig.from_pretrained(name)
    model = AutoModel.from_config(cfg)
    print(name, count(model), cfg.num_hidden_layers, cfg.max_position_embeddings)


# Practice and Review



# What Comes Next
