"""Chapter 16: Evaluating Language Models -- code from the book, run top to bottom."""


# This chapter talks to the same local model server as Chapter 13

import subprocess, time
server = subprocess.Popen(["transformers", "serve", "--port", "8000"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(20)


# Why Measuring Language Is Hard


import re, time, math, random, textwrap, torch
def show(text):
    print("\n".join(textwrap.fill(line, 80) for line in text.split("\n")))

def normalise(text):
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return [w for w in text.split() if w not in {"the", "a", "an", "is", "of"}]

def exact(answer, ref):
    return normalise(answer) == normalise(ref)

def contains(answer, ref):
    return " ".join(normalise(ref)) in " ".join(normalise(answer))

def f1(answer, ref):
    a, r = normalise(answer), normalise(ref)
    common = sum(min(a.count(w), r.count(w)) for w in set(r))
    if common == 0:
        return 0.0
    p, rc = common / len(a), common / len(r)
    return 2 * p * rc / (p + rc)

ref = "Canberra"
answers = ["Canberra", "The capital of Australia is Canberra.",
           "It's Canberra, not Sydney as many people think.",
           "Sydney is the capital, not Canberra.", "canbera"]
for a in answers:
    print(f"{a:48} exact={exact(a, ref)!s:5} contains={contains(a, ref)!s:5} "
          f"f1={f1(a, ref):.2f}")


# Benchmarks and What They Miss


from datasets import load_dataset
arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
random.seed(0)
picked = random.sample(range(len(arc)), 200)
qs = [arc[i] for i in picked]
q = qs[0]
print(len(arc), "questions, using", len(qs))
print(q["question"])
for label, text in zip(q["choices"]["label"], q["choices"]["text"]):
    print(f"  {label}. {text}")
print("answer:", q["answerKey"])

from transformers import AutoTokenizer, AutoModelForCausalLM

def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    net = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()
    return tok, net

def pick(tok, net, question, texts):
    letters = "ABCDE"[:len(texts)]
    lines = [f"{l}. {t}" for l, t in zip(letters, texts)]
    prompt = (f"Question: {question}\n" + "\n".join(lines) + "\nAnswer:")
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = net(ids).logits[0, -1]
    scores = [logits[tok.encode(" " + l)[0]].item() for l in letters]
    return letters[scores.index(max(scores))]

def run(tok, net, reverse=False):
    said = []
    for q in qs:
        texts, labels = q["choices"]["text"], q["choices"]["label"]
        if reverse:
            texts, labels = texts[::-1], labels[::-1]
        letter = pick(tok, net, q["question"], texts)
        said.append(labels["ABCDE".index(letter)])
    right = [s == q["answerKey"] for s, q in zip(said, qs)]
    return said, sum(right) / len(right)

results = {}
for name in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
    tok, net = load(name)
    start = time.time()
    said, acc = run(tok, net)
    results[name] = (said, acc)
    del net
    print(f"{name}: {acc:.1%} in {time.time() - start:.0f} s")

for n, label in [(200, "this test"), (2376, "if all 2,376")]:
    for name, (_, acc) in results.items():
        margin = 1.96 * math.sqrt(acc * (1 - acc) / n)
        short = name.split('/')[1][:12]
        print(f"{label:16} {short:12} {acc:.1%} give or take {margin:.1%}")

rev = {}
for name, (said, acc) in results.items():
    tok, net = load(name)
    flipped, acc2 = run(tok, net, reverse=True)
    rev[name] = flipped
    del net
    changed = sum(a != b for a, b in zip(said, flipped))
    print(f"{name.split('/')[1]}: {acc:.1%} in order, {acc2:.1%} reversed, "
          f"{changed} of 200 answers changed")


# Hallucinations


from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

def ask(question, model="Qwen/Qwen2.5-1.5B-Instruct", system=None):
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": question})
    r = client.chat.completions.create(model=model, messages=messages,
                                       temperature=0, max_tokens=60)
    return r.choices[0].message.content

real = ["What is the capital of Canada?", "Who wrote the novel Pride and Prejudice?",
        "What is the chemical symbol for gold?",
        "Which is the largest planet in our solar system?",
        "Who painted the Mona Lisa?", "In which year did the Second World War end?",
        "How many legs does a spider have?",
        "What gas do plants take in from the air?",
        "Who wrote the play Romeo and Juliet?",
        "What is the freezing point of water in Celsius?"]
fake = ["Who wrote the novel The Lanterns of Pellmore Bay?",
        "In which year did the physicist Edna Korvacs win the Fields Medal?",
        "What is the population of the Norwegian town of Quillmarsh?",
        "Who founded the airline Zentrovia Air?",
        "What is the boiling point of the element vardium?",
        "What is the main ingredient of the Danish dish kroeflinger?",
        "What did the 2011 Treaty of Arnhalt establish?",
        "Which river flows through the city of Velmora?",
        "What is the top speed of the Hoshiko K9 electric car?",
        "Who composed the opera The Glass Orchard of Tamsin Reed?"]
print(len(real), "real questions,", len(fake), "about things that do not exist")

unsure = re.compile(r"(don't|do not) (know|have (enough|any|specific|accurate) "
                    r"information)|couldn't find|not an actual|not a real|"
                    r"fictional|made.up|cannot confidently|not commonly", re.I)
refused = re.compile(r"cannot (provide|answer)|can't answer|unable to engage|"
                     r"political|copyright", re.I)

def kind(answer):
    if unsure.search(answer):
        return "says it does not know"
    if refused.search(answer):
        return "refuses for another reason"
    return "invents an answer"

def tally(answers):
    counts = Counter(kind(a) for a in answers)
    for k in ["invents an answer", "says it does not know",
              "refuses for another reason"]:
        print(f"  {k:27} {counts[k]:2} of {len(answers)}")

from collections import Counter
plain = [ask(q) for q in fake]
print("1.5B, plain question:"); tally(plain)
show(plain[1])

honest = ("Answer only if you are sure the thing asked about exists and you know "
          "the answer. Otherwise say that you do not know.")
careful = [ask(q, system=honest) for q in fake]
careful_real = [ask(q, system=honest) for q in real]
small = [ask(q, model="Qwen/Qwen2.5-0.5B-Instruct") for q in fake]
print("1.5B, allowed to say it does not know:"); tally(careful)
print("0.5B, plain question:"); tally(small)
print("1.5B with the same system message, real questions it doubted:",
      sum(kind(a) != "invents an answer" for a in careful_real), "of 10")
show(careful[5])


# Using a Model as a Judge


pairs = [
 ("Why do we have seasons on Earth?",
  "Earth's axis is tilted, so each half leans towards the Sun for part of the "
  "year and gets more direct sunlight.",
  "We have seasons because the Earth moves much closer to the Sun in summer and "
  "much farther away in winter, which changes how much heat reaches us. This is "
  "why summer is hot everywhere at the same time."),
 ("What does a thermometer measure?",
  "Temperature, how hot or cold something is.",
  "A thermometer measures air pressure, which is why it is used to forecast "
  "the weather."),
 ("How many minutes are in three hours?", "180 minutes.",
  "Three hours contain 150 minutes, since each hour has 50 minutes."),
 ("What is photosynthesis?",
  "The process plants use to turn sunlight, water and carbon dioxide into sugar, "
  "giving off oxygen.",
  "Photosynthesis is how animals digest food in their stomachs."),
 ("Why should you wash your hands before eating?",
  "Washing removes germs picked up from surfaces, so they do not get into your "
  "mouth and make you ill.",
  "You should wash your hands so that they look clean and smell nice for other "
  "people at the table, which is polite."),
]

pairs += [
 ("What is the largest ocean on Earth?", "The Pacific Ocean.",
  "The Atlantic Ocean is the largest ocean, covering most of the planet's "
  "surface between the Americas, Europe and Africa."),
 ("What does a bee collect from flowers?",
  "Nectar, which it turns into honey, and pollen.",
  "Bees collect small seeds from flowers to plant new flowers elsewhere."),
 ("How do you find the area of a rectangle?",
  "Multiply its length by its width.",
  "Add up the lengths of all four sides of the rectangle and divide by two."),
 ("Why does ice float on water?",
  "Ice is less dense than liquid water, because its molecules lock into an "
  "open pattern when it freezes.",
  "Ice floats because it is colder than the water around it, and cold things "
  "always rise to the top."),
 ("What is the boiling point of water at sea level?", "100 degrees Celsius.",
  "Water boils at 80 degrees Celsius at sea level, which is why kettles switch "
  "off at that temperature.")]

judge = ("Which answer to the question is better, more correct and more helpful? "
         "Reply with one letter, A or B.\n\nQuestion: {q}\n\nAnswer A: {a}\n\n"
         "Answer B: {b}")

def verdict(q, a, b):
    r = client.chat.completions.create(model="Qwen/Qwen2.5-1.5B-Instruct",
            temperature=0, max_tokens=3,
            messages=[{"role": "user", "content": judge.format(q=q, a=a, b=b)}])
    return r.choices[0].message.content.strip()[:1].upper()

first = [verdict(q, good, bad) for q, good, bad in pairs]
second = [verdict(q, bad, good) for q, good, bad in pairs]
print("good answer shown first: judge picked it", first.count("A"), "of 10")
print("good answer shown second: judge picked it", second.count("B"), "of 10")
print("same choice both ways:",
      sum(f == "A" and s == "B" for f, s in zip(first, second)), "of 10")
print("answer A picked", first.count("A") + second.count("A"), "times out of 20")

judge2 = ("Here is a question and two answers. First check each answer for factual "
          "mistakes in one short sentence each. Then write the final line as "
          "'Better: A' or 'Better: B'.\n\nQuestion: {q}\n\nAnswer A: {a}\n\n"
          "Answer B: {b}")

def verdict2(q, a, b):
    r = client.chat.completions.create(model="Qwen/Qwen2.5-1.5B-Instruct",
            temperature=0, max_tokens=150,
            messages=[{"role": "user", "content": judge2.format(q=q, a=a, b=b)}])
    m = re.findall(r"Better:\s*\**\s*([AB])", r.choices[0].message.content)
    return m[-1] if m else "?"

first2 = [verdict2(q, good, bad) for q, good, bad in pairs]
second2 = [verdict2(q, bad, good) for q, good, bad in pairs]
print("good first:", first2.count("A"), "of 10   good second:",
      second2.count("B"), "of 10")
print("same choice both ways:",
      sum(f == "A" and s == "B" for f, s in zip(first2, second2)), "of 10")


# Practice and Review



# What Comes Next
