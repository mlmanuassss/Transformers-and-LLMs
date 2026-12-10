"""Chapter 17: Capstone: Building a Small LLM Application -- code from the book, run top to bottom."""


# This chapter talks to the same local model server as Chapter 13

import subprocess, time
server = subprocess.Popen(["transformers", "serve", "--port", "8000"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(20)


# Choosing the Problem


import re, time, json, textwrap
from collections import Counter
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
used = Counter()

def show(text):
    print("\n".join(textwrap.fill(line, 80) for line in text.split("\n")))

def ask(prompt, system=None, max_tokens=150):
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    r = client.chat.completions.create(model=MODEL, messages=messages,
                                       temperature=0, max_tokens=max_tokens)
    used["in"] += r.usage.prompt_tokens; used["out"] += r.usage.completion_tokens
    return r.choices[0].message.content

emails = [
 ("Hi, I ordered a helmet last Monday (order BK-20417) and the "
  "tracking hasn't moved in five days. When will it arrive?",
  "order_status", "high", "BK-20417"),
 ("Do your touring tyres fit a 700x35c rim? Thinking of buying two.",
  "product_question", "normal", None),
 ("The rear light I got in order BK-19982 was cracked when I opened "
  "the box. Very disappointed.",
  "damaged_item", "high", "BK-19982"),
 ("I'd like to send back the gloves from BK-20103, they're too small."
  " How do I return them?",
  "return_refund", "normal", "BK-20103"),
 ("Are you open on bank holidays? I want to come in and look at "
  "e-bikes.",
  "other", "normal", None),
 ("Order BK-20550 still says processing after a week. I need it for a"
  " race on Saturday!!",
  "order_status", "high", "BK-20550"),
 ("Is the Trailmaster saddle suitable for long rides? My back hurts "
  "on my current one.",
  "product_question", "normal", None),
 ("You refunded me 20 pounds but the jacket cost 45. Order BK-19870. "
  "Please fix this.",
  "return_refund", "high", "BK-19870"),
 ("The brake cable in my kit snapped the first time I used it. That "
  "could have caused a crash. Order BK-20311.",
  "damaged_item", "high", "BK-20311"),
 ("Hello, just wanted to say the repair team did a great job on my "
  "wheel. Thanks!",
  "other", "normal", None),
 ("Can I change the delivery address on BK-20622? It hasn't shipped "
  "yet I think.",
  "order_status", "normal", "BK-20622"),
 ("What's the difference between your two bike locks, the Gold and "
  "the Silver?",
  "product_question", "normal", None),
 ("I returned the pump two weeks ago and still no refund. Order "
  "number BK-19754.",
  "return_refund", "high", "BK-19754"),
 ("Do you do gift cards? Birthday present for my brother.",
  "other", "normal", None),
 ("My new bottle cage arrived bent, one screw hole is missing too. "
  "BK-20480",
  "damaged_item", "high", "BK-20480"),
 ("When do you expect the red Velo 3 to be back in stock?",
  "product_question", "normal", None),
]

emails += [
 ("Where is my order BK-20701? It was meant to arrive yesterday and I"
  " leave on holiday tomorrow.",
  "order_status", "high", "BK-20701"),
 ("Can these mudguards be fitted to a bike with disc brakes?",
  "product_question", "normal", None),
 ("The handlebar tape in BK-20655 came with the wrong colour, I "
  "ordered black and got pink. I want to swap it.",
  "return_refund", "normal", "BK-20655"),
 ("Box arrived soaking wet and the bike computer inside won't turn "
  "on. Order BK-20690.",
  "damaged_item", "high", "BK-20690"),
 ("Are you hiring for the summer? I'm a keen cyclist and good with "
  "tools.",
  "other", "normal", None),
 ("Hi, has BK-20733 been sent yet? No rush, just checking.",
  "order_status", "normal", "BK-20733"),
 ("I was charged twice for order BK-20612, please refund the extra "
  "payment.",
  "return_refund", "high", "BK-20612"),
 ("Which chain lube do you recommend for wet weather?",
  "product_question", "normal", None),
]

dev, test = emails[:16], emails[16:]
print(len(dev), "emails to build with,", len(test), "kept back for the final test")
show(str(Counter(e[1] for e in emails)))
show(str(Counter(e[2] for e in emails)))


# Designing the Prompts and the Flow


from typing import Literal, Optional
from pydantic import BaseModel, ValidationError

class Ticket(BaseModel):
    category: Literal["order_status", "return_refund", "damaged_item",
                      "product_question", "other"]
    urgency: Literal["high", "normal"]
    order_number: Optional[str] = None
    summary: str

def clean(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return text

def read_email(prompt, tries=2):
    for attempt in range(tries):
        text = ask(prompt)
        try:
            return Ticket.model_validate_json(clean(text))
        except ValidationError as err:
            prompt += (f"\n\nYour reply was not valid "
                       f"({err.errors()[0]['msg']}). Try again.")
    return None


# Building and Testing It


v1 = ("Read this customer email to a bike shop. Reply with one JSON object only, "
      "with the keys category (one of order_status, return_refund, damaged_item, "
      "product_question, other), urgency (high or normal), order_number (or null) "
      "and summary.\n\nEmail: {e}")

def evaluate(make_ticket, rows):
    marks = Counter(); wrong = []
    for e, cat, urg, num in rows:
        t = make_ticket(e)
        if t is None:
            wrong.append((e, "no valid JSON")); continue
        marks["valid"] += 1
        marks["category"] += t.category == cat
        marks["urgency"] += t.urgency == urg
        marks["order"] += t.order_number == num
        if t.category != cat:
            wrong.append((e, f"category {t.category}, should be {cat}"))
        if t.urgency != urg:
            wrong.append((e, f"urgency {t.urgency}, should be {urg}"))
        if t.order_number != num:
            wrong.append((e, f"order {t.order_number}, should be {num}"))
    print("  ".join(f"{k} {marks[k]}/{len(rows)}"
                    for k in ["valid", "category", "urgency", "order"]))
    return marks, wrong

marks1, wrong1 = evaluate(lambda e: read_email(v1.format(e=e)), dev)

for e, problem in wrong1:
    show(f"- {problem}: {e[:60]}...")


# Measuring and Improving It


v2 = ("You sort customer emails for a bike shop. Reply with one JSON object only, "
      "no code fences, with the keys category, urgency and summary.\n"
      "category must be one of:\n"
      "  order_status: where an order is, delivery times, changing a delivery\n"
      "  return_refund: sending something back, swaps, refunds, payment problems\n"
      "  damaged_item: something arrived broken, faulty or failed in use\n"
      "  product_question: questions about products before buying\n"
      "  other: anything else, such as opening times, jobs, thanks, gift cards\n"
      "urgency is high when the customer is waiting on money, a delivery is late, "
      "something arrived broken or unsafe, or they mention a deadline; "
      "otherwise normal.\n"
      "summary is at most 15 words.\n\nEmail: {e}")

def read_email_v2(e):
    found = re.findall(r"BK-\d{5}", e)
    t = read_email(v2.format(e=e))
    if t is not None:
        t.order_number = found[0] if found else None
    return t

marks2, wrong2 = evaluate(read_email_v2, dev)
for e, problem in wrong2:
    show(f"- {problem}: {e[:60]}...")

print("version 1 on the test emails:")
_ = evaluate(lambda e: read_email(v1.format(e=e)), test)
print("version 2 on the test emails:")
marks_t, wrong_t = evaluate(read_email_v2, test)
for e, problem in wrong_t:
    show(f"- {problem}: {e[:60]}...")

policy = ("Shop facts. Returns: within 30 days, unused, with a free return label "
          "we email you. Refunds: paid within 5 working days of the return "
          "arriving. Damaged or faulty items: reply with a photo and we send a "
          "replacement free. Delivery: 2 to 4 working days. Open Monday to "
          "Saturday, 9 to 6, closed Sundays and bank holidays.")
writer = ("You write short, friendly replies for a bike shop called Spoke & Chain. "
          "Use only the shop facts you are given; never invent prices, dates, "
          "phone numbers or links. If the facts do not answer the question, say "
          "that a member of the team will reply within one working day. Keep "
          "replies under 100 words and sign them 'The Spoke & Chain team'.")

def draft(e, t):
    prompt = (f"{policy}\n\nTicket: {t.model_dump_json()}\n\n"
              f"Customer email: {e}\n\nWrite the reply.")
    return ask(prompt, system=writer, max_tokens=200)

e = test[3][0]
t = read_email_v2(e)
show(t.model_dump_json())
show(draft(e, t))

def checks(e, t, reply):
    num = re.findall(r"BK-\d{5}", e)
    return {"mentions order": not num or num[0] in reply,
            "under 100 words": len(reply.split()) <= 100,
            "no invented links": not re.search(r"http|www\.|\.com", reply),
            "no phone numbers":
                not re.search(r"\d{3}[ -]?\d{3,4}[ -]?\d{3,4}", reply),
            "signed": "Spoke & Chain team" in reply}

passed = Counter(); replies = []
before, start = Counter(used), time.time()
for e, *_ in test:
    t = read_email_v2(e)
    reply = draft(e, t)
    replies.append(reply)
    for name, ok in checks(e, t, reply).items():
        passed[name] += ok
seconds = time.time() - start
for name, n in passed.items():
    print(f"{name:18} {n}/{len(test)}")

n = len(test)
tin, tout = (used["in"] - before["in"]) / n, (used["out"] - before["out"]) / n
cost = tin / 1e6 * 0.40 + tout / 1e6 * 1.60
print(f"per email: {tin:.0f} tokens in, {tout:.0f} out, {seconds / n:.0f} s here")
print(f"10,000 emails at Chapter 13's example prices: ${cost * 10_000:.2f}")


# Writing It Up



# Practice and Review



# What Comes Next
