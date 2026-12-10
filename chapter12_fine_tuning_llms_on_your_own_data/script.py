"""Chapter 12: Fine Tuning LLMs on Your Own Data -- code from the book, run top to bottom."""



# From Base Model to Assistant


import torch, textwrap
from transformers import AutoTokenizer, AutoModelForCausalLM

def show(text):
    print("\n".join(textwrap.fill(line, 80) for line in text.split("\n")))

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
base = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M").eval()
question = "What are three tips for staying healthy?"
ids = tok(question, return_tensors="pt").input_ids
out = base.generate(ids, max_new_tokens=50, do_sample=False,
                    pad_token_id=tok.eos_token_id)
show(tok.decode(out[0, ids.shape[1]:]))

itok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
inst = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct").eval()
chat = itok.apply_chat_template([{"role": "user", "content": question}],
                                tokenize=False, add_generation_prompt=True)
print(chat)

x = itok(chat, return_tensors="pt").input_ids
out = inst.generate(x, max_new_tokens=60, do_sample=False,
                    pad_token_id=itok.eos_token_id)
show(itok.decode(out[0, x.shape[1]:], skip_special_tokens=True))


# Instruction Tuning


from datasets import load_dataset

dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
keep = dolly.filter(lambda r: r["context"] == "" and len(r["response"]) < 400
                    and r["category"] in ("open_qa", "general_qa", "brainstorming"))
keep = keep.shuffle(seed=0)
train, test = keep.select(range(2000)), keep.select(range(2000, 2050))
print(len(dolly), len(keep))
show(train[0]["instruction"])
show(train[0]["response"])

def fmt(instruction):
    return f"### Instruction:\n{instruction}\n\n### Response:\n"

def encode(row, max_len=192):
    p = tok(fmt(row["instruction"])).input_ids
    r = tok(row["response"] + tok.eos_token).input_ids
    ids = (p + r)[:max_len]
    labels = ([-100] * len(p) + r)[:max_len]
    return ids, labels

ids, labels = encode(train[0])
print(len(ids), sum(l == -100 for l in labels))
show(fmt(train[0]["instruction"]))


# Low Rank Adaptation (LoRA)


import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base_layer, r=8, alpha=16):
        super().__init__()
        self.base = base_layer
        self.base.weight.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base_layer.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base_layer.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

layer = nn.Linear(576, 576, bias=False)
lora = LoRALinear(layer)
x = torch.randn(2, 576)
print(layer.weight.numel(), lora.A.numel() + lora.B.numel())
print(torch.allclose(layer(x), lora(x)))

from peft import LoraConfig, get_peft_model

torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M")
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, config)
model.print_trainable_parameters()

def make_batch(rows):
    pairs = [encode(r) for r in rows]
    L = max(len(i) for i, _ in pairs)
    pad = tok.eos_token_id
    ids = torch.tensor([i + [pad] * (L - len(i)) for i, _ in pairs])
    lab = torch.tensor([l + [-100] * (L - len(l)) for _, l in pairs])
    mask = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in pairs])
    return ids, lab, mask

@torch.no_grad()
def test_loss(m):
    m.eval(); total = 0
    for i in range(0, 50, 10):
        ids, lab, mask = make_batch(test.select(range(i, i + 10)))
        total += m(input_ids=ids, labels=lab, attention_mask=mask).loss.item()
    m.train(); return total / 5

print(round(test_loss(base), 3))

import time

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
model.train(); start = time.time(); hist = []
for step in range(250):
    rows = train.select(range(step * 8, step * 8 + 8))
    ids, lab, mask = make_batch(rows)
    loss = model(input_ids=ids, labels=lab, attention_mask=mask).loss
    loss.backward(); opt.step(); opt.zero_grad()
    hist.append(loss.item())
    if (step + 1) % 50 == 0:
        print(step + 1, round(sum(hist[-50:]) / 50, 3), round(time.time() - start))
print(round(test_loss(model), 3))

def answer(m, instruction, n=60):
    m.eval()
    x = tok(fmt(instruction), return_tensors="pt").input_ids
    out = m.generate(input_ids=x, max_new_tokens=n, do_sample=False,
                     no_repeat_ngram_size=3, pad_token_id=tok.eos_token_id,
                     eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, x.shape[1]:], skip_special_tokens=True).strip()

def compare(q):
    with model.disable_adapter():
        b = answer(model, q)
    a = answer(model, q)
    print("Q:", q); print("BEFORE:"); show(b); print("AFTER:"); show(a)

compare(question)

for q in ["Give me two ideas for a rainy weekend.", "What is the capital of Japan?"]:
    compare(q); print()


# Learning from Human Preferences


import os, urllib.request
if not os.path.exists("pairs.json"):
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/MLManuals/Transformers-and-LLMs/main/"
        "chapter12_fine_tuning_llms_on_your_own_data/pairs.json", "pairs.json")

import json
pairs = json.load(open("pairs.json"))
train_pairs, test_pairs = pairs[:14], pairs[14:]
print(len(train_pairs), len(test_pairs))
for part in train_pairs[0]:
    show(part)

def resp_logp(m, prompt, response):
    p = tok(fmt(prompt)).input_ids
    r = tok(response + tok.eos_token).input_ids
    x = torch.tensor([p + r])
    lp = m(input_ids=x).logits[0, :-1].log_softmax(-1)
    picked = lp.gather(1, x[0, 1:, None])[:, 0]
    return picked[len(p) - 1:].sum()

with torch.no_grad():
    model.eval()
    ref = [(resp_logp(model, q, c).item(), resp_logp(model, q, r).item())
           for q, c, r in pairs]

import torch.nn.functional as F

beta = 0.1
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
model.train(); hist = []
for epoch in range(4):
    for i in range(14):
        q, c, r = pairs[i]
        diff = ((resp_logp(model, q, c) - ref[i][0])
                - (resp_logp(model, q, r) - ref[i][1]))
        loss = -F.logsigmoid(beta * diff)
        loss.backward(); opt.step(); opt.zero_grad()
        hist.append(loss.item())
    print(epoch + 1, round(sum(hist[-14:]) / 14, 3))

with torch.no_grad():
    model.eval()
    for i in range(14, len(pairs)):
        q, c, r = pairs[i]
        pc, pr = resp_logp(model, q, c).item(), resp_logp(model, q, r).item()
        print(i - 13, round(pc - ref[i][0], 2), round(pr - ref[i][1], 2))


# Practice and Review



# What Comes Next
