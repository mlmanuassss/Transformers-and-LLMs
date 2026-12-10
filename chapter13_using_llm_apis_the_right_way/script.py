"""Chapter 13: Using LLM APIs the Right Way -- code from the book, run top to bottom."""



# Talking to a Hosted Model


import subprocess, time, textwrap

server = subprocess.Popen(["transformers", "serve", "--port", "8000"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(20)

def show(text):
    print("\n".join(textwrap.fill(line, 80) for line in text.split("\n")))

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

reply = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user",
               "content": "In two sentences, what does a librarian do?"}],
    temperature=0)
show(reply.choices[0].message.content)

print("model:        ", reply.model)
print("finish reason:", reply.choices[0].finish_reason)
print("tokens in:    ", reply.usage.prompt_tokens)
print("tokens out:   ", reply.usage.completion_tokens)
print("total:        ", reply.usage.total_tokens)


# Messages, Roles and Context Windows


def ask(messages, **settings):
    r = client.chat.completions.create(model=MODEL, messages=messages,
                                       temperature=0, **settings)
    return r.choices[0].message.content

question = {"role": "user", "content": "What is gravity?"}
teacher = {"role": "system", "content":
           "You teach ten year olds. Answer in at most two short sentences."}
print("WITHOUT A SYSTEM MESSAGE:"); show(ask([question]))
print("\nWITH A SYSTEM MESSAGE:"); show(ask([teacher, question]))

first = [{"role": "user", "content": "Hi! My name is Priya and I grow tomatoes."}]
hello = ask(first)
print("REPLY 1:"); show(hello)
second = [{"role": "user", "content": "What is my name, and what do I grow?"}]
print("\nREPLY 2, ASKED ON ITS OWN:"); show(ask(second))

history = first + [{"role": "assistant", "content": hello}] + second
print("REPLY 2, WITH THE HISTORY SENT AGAIN:"); show(ask(history))

from transformers import AutoTokenizer, AutoConfig
tok = AutoTokenizer.from_pretrained(MODEL)
text = tok.apply_chat_template(first, tokenize=False, add_generation_prompt=True)
print(text)
print(len(tok(text).input_ids), "tokens")

print(AutoConfig.from_pretrained(MODEL).max_position_embeddings)

def count(messages):
    text = tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True)
    return len(tok(text).input_ids)

talk = [{"role": "system", "content": "You are a friendly cooking helper."}]
sent = []
for turn in range(1, 31):
    talk.append({"role": "user", "content":
                 f"Question {turn}: what can I cook with rice, eggs and spinach?"})
    sent.append(count(talk))
    talk.append({"role": "assistant",
                 "content": "Try egg fried rice with spinach. " * 12})
print(sent[:5], "...", sent[-1])
print("sent in total over 30 turns:", sum(sent))

def trim(messages, budget):
    system, rest = messages[:1], messages[1:]
    while count(system + rest) > budget and len(rest) > 1:
        rest = rest[2:]
    return system + rest

short = trim(talk, 500)
print(count(talk), "tokens before,", count(short), "after")
print(len(talk), "messages before,", len(short), "after")
print(short[1]["content"])


# Tokens, Cost and Speed


import tiktoken
gpt = tiktoken.get_encoding("o200k_base")
texts = {"English": "The weather is lovely today, so we are going to the park.",
         "Welsh":   "Mae'r tywydd yn hyfryd heddiw, felly rydyn ni'n mynd i'r parc.",
         "Python":  "for i in range(10):\n    print(i * i)",
         "Number":  "3.14159265358979"}
for name, t in texts.items():
    print(f"{name:8} {len(t):3} characters  "
          f"{len(tok(t).input_ids):3} Qwen tokens  "
          f"{len(gpt.encode(t)):3} GPT 4o tokens")

def cost(tokens_in, tokens_out, price_in, price_out):
    return tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out

full = cost(sum(sent), 30 * 110, price_in=0.40, price_out=1.60)
kept = cost(sum(min(n, 500) for n in sent), 30 * 110, 0.40, 1.60)
print(f"one 30 turn chat, full history: ${full:.4f}")
print(f"one 30 turn chat, trimmed:      ${kept:.4f}")
print(f"10,000 chats a day: ${full * 10_000:,.2f} against ${kept * 10_000:,.2f}")

start = time.time(); first_at = None; pieces = []
stream = client.chat.completions.create(
    model=MODEL, temperature=0, stream=True, max_tokens=120,
    messages=[{"role": "user", "content": "Write four sentences about the moon."}])
for chunk in stream:
    piece = chunk.choices[0].delta.content if chunk.choices else None
    if piece:
        if first_at is None:
            first_at = time.time() - start
        pieces.append((round(time.time() - start, 2), piece))
total = time.time() - start
print(f"first token after {first_at:.2f} s, all {len(pieces)} after {total:.1f} s")
print(f"{len(pieces) / (total - first_at):.1f} tokens per second")
print(pieces[:4])

r = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=20,
        messages=[{"role": "user", "content": "Write four sentences about the moon."}])
print(r.choices[0].finish_reason)
show(r.choices[0].message.content)


# Open Models You Can Run Yourself


small = "Qwen/Qwen2.5-0.5B-Instruct"
puzzle = [{"role": "user", "content": "Which is heavier, a kilogram of feathers "
           "or a kilogram of iron? Answer in one sentence."}]
for m in [small, MODEL]:
    client.chat.completions.create(model=m, max_tokens=1, messages=puzzle)
    start = time.time()
    r = client.chat.completions.create(model=m, temperature=0, messages=puzzle)
    n = r.usage.completion_tokens
    print(f"{m}: {n} tokens in {time.time() - start:.1f} s")
    show(r.choices[0].message.content)

from transformers import AutoModelForCausalLM
for m in [small, MODEL]:
    net = AutoModelForCausalLM.from_pretrained(m)
    n = sum(p.numel() for p in net.parameters())
    print(f"{m}: {n:,} weights, {n * 2 / 1e9:.2f} GB at 16 bits, "
          f"{n * 0.5 / 1e9:.2f} GB at 4 bits")


# Practice and Review



# What Comes Next
