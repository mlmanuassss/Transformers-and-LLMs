"""Chapter 11: Sampling and Decoding -- code from the book, run top to bottom."""



# Greedy Decoding and Its Problems


import torch, textwrap
from transformers import AutoTokenizer, AutoModelForCausalLM

def show(text):
    print("\n".join(textwrap.fill(line, 80) for line in text.split("\n")))

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
prompt = "The best way to learn a new language is"
ids = tok(prompt, return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=40, do_sample=False,
                     pad_token_id=tok.eos_token_id)
show(tok.decode(out[0]))

def logprob(seq, start):
    with torch.no_grad():
        lp = model(seq).logits[0, :-1].log_softmax(-1)
    picked = lp.gather(1, seq[0, 1:, None])[:, 0]
    return picked[start - 1:].sum().item()

n = ids.shape[1]
print(n, round(logprob(out, n), 2))
words = tok.decode(out[0, n:]).split()
grams = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
print(len(grams), len(set(grams)))


# Beam Search


beam = model.generate(ids, max_new_tokens=40, num_beams=5, do_sample=False,
                      pad_token_id=tok.eos_token_id)
show(tok.decode(beam[0]))
print(round(logprob(beam, n), 2))

beam3 = model.generate(ids, max_new_tokens=40, num_beams=5, do_sample=False,
                       no_repeat_ngram_size=3, pad_token_id=tok.eos_token_id)
show(tok.decode(beam3[0]))
print(round(logprob(beam3, n), 2))


# Temperature


with torch.no_grad():
    logits = model(ids).logits[0, -1]
for T in [0.5, 1.0, 1.5]:
    p = (logits / T).softmax(-1)
    top = p.topk(4)
    print(T, [(tok.decode(int(i)), round(v.item(), 3))
              for v, i in zip(top.values, top.indices)])

for T in [0.3, 1.0, 1.8]:
    torch.manual_seed(0)
    s = model.generate(ids, max_new_tokens=25, do_sample=True, temperature=T,
                       top_k=0, pad_token_id=tok.eos_token_id)
    print("temperature", T)
    show(repr(tok.decode(s[0, n:])))


# Top k and Top p Sampling


def nucleus_size(text, p=0.9):
    x = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        probs = model(x).logits[0, -1].softmax(-1)
    sorted_p = probs.sort(descending=True).values
    return int((sorted_p.cumsum(0) < p).sum()) + 1

for text in ["The capital of France is", "My favourite food is",
             "The best way to learn a new language is"]:
    print(nucleus_size(text), text)

for name, kw in [("top k 50", dict(top_k=50)), ("top p 0.9", dict(top_k=0, top_p=0.9))]:
    torch.manual_seed(0)
    s = model.generate(ids, max_new_tokens=25, do_sample=True,
                       pad_token_id=tok.eos_token_id, **kw)
    print(name)
    show(repr(tok.decode(s[0, n:])))

def distinct2(texts):
    pairs = [tuple(t.split()[i:i + 2])
             for t in texts for i in range(len(t.split()) - 1)]
    return len(set(pairs)) / len(pairs)

settings = {"greedy": dict(do_sample=False),
            "beam 5": dict(do_sample=False, num_beams=5),
            "T = 1.0": dict(do_sample=True, top_k=0),
            "T = 0.7": dict(do_sample=True, top_k=0, temperature=0.7),
            "top k 50": dict(do_sample=True, top_k=50),
            "top p 0.9": dict(do_sample=True, top_k=0, top_p=0.9)}
for name, kw in settings.items():
    torch.manual_seed(0)
    texts, lps = [], []
    for _ in range(1 if not kw["do_sample"] else 10):
        s = model.generate(ids, max_new_tokens=50, pad_token_id=tok.eos_token_id, **kw)
        texts.append(tok.decode(s[0, n:]))
        lps.append(logprob(s, n) / (s.shape[1] - n))
    print(name, round(distinct2(texts), 3), round(sum(lps) / len(lps), 2))


# Practice and Review



# What Comes Next
