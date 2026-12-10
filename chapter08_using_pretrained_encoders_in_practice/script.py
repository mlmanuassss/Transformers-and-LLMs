"""Chapter 8: Using Pretrained Encoders in Practice -- code from the book, run top to bottom."""



# Loading a Pretrained Model


import torch
from transformers import pipeline

clf = pipeline("sentiment-analysis",
               model="distilbert-base-uncased-finetuned-sst-2-english")
reviews = ["The acting was wonderful and the story kept me hooked.",
           "Two hours of my life I will never get back.",
           "The film was not bad at all."]
for r in clf(reviews):
    print(r["label"], round(r["score"], 3))

from transformers import AutoTokenizer, AutoModelForSequenceClassification

name = "distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)
batch = tok(reviews, padding=True, return_tensors="pt")
with torch.no_grad():
    logits = model(**batch).logits
print(batch.input_ids.shape)
print(logits.round(decimals=2))
print(logits.softmax(-1).round(decimals=3))
print(model.config.id2label)


# Fine Tuning for Text Classification


from datasets import load_dataset

sst = load_dataset("stanfordnlp/sst2")
train = sst["train"].shuffle(seed=0).select(range(2000))
valid = sst["validation"]
print(len(train), len(valid))
print(train[0])
print(sum(train["label"]) / len(train))

from transformers import AutoModel
from sklearn.linear_model import LogisticRegression

base_tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
base = AutoModel.from_pretrained("distilbert-base-uncased").eval()
enc = lambda t: base_tok(t, padding=True, truncation=True,
                         max_length=64, return_tensors="pt")
def embed(texts):
    out = []
    for i in range(0, len(texts), 64):
        with torch.no_grad():
            out.append(base(**enc(texts[i:i+64])).last_hidden_state[:, 0])
    return torch.cat(out).numpy()

Xtr, Xva = embed(train["sentence"]), embed(valid["sentence"])
lr = LogisticRegression(max_iter=2000).fit(Xtr, train["label"])
print(Xtr.shape, round(lr.score(Xva, valid["label"]), 3))

torch.manual_seed(0)
ft = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2)
print(sum(p.numel() for p in ft.classifier.parameters()),
      sum(p.numel() for p in ft.pre_classifier.parameters()))

def evaluate(m):
    m.eval(); right = 0
    for i in range(0, len(valid), 64):
        with torch.no_grad():
            pred = m(**enc(valid["sentence"][i:i+64])).logits.argmax(-1)
        right += (pred == torch.tensor(valid["label"][i:i+64])).sum().item()
    return right / len(valid)
print(round(evaluate(ft), 3))

opt = torch.optim.AdamW(ft.parameters(), lr=3e-5)
texts, labels = train["sentence"], torch.tensor(train["label"])
for epoch in range(2):
    ft.train(); order = torch.randperm(len(texts)); total = 0
    for i in range(0, len(texts), 32):
        idx = order[i:i+32].tolist()
        loss = ft(**enc([texts[j] for j in idx]), labels=labels[idx]).loss
        loss.backward(); opt.step(); opt.zero_grad()
        total += loss.item()
    print(epoch + 1, round(total / (len(texts) / 32), 3), round(evaluate(ft), 3))

full = AutoModelForSequenceClassification.from_pretrained(name)
print(round(evaluate(full), 3))
with torch.no_grad():
    print(ft(**enc(reviews)).logits.softmax(-1).round(decimals=3))


# Finding Names with Token Classification


ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
s = ("Sundar Pichai announced the new Pixel phone at a Google event "
     "in New York on Tuesday.")
for e in ner(s):
    print(e["entity_group"], e["word"], round(float(e["score"]), 3))

from transformers import AutoModelForTokenClassification

ntok = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
nmodel = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
x = ntok("Ada Lovelace lived in London.", return_tensors="pt")
with torch.no_grad():
    tags = nmodel(**x).logits.argmax(-1)[0]
for t, w, g in zip(ntok.convert_ids_to_tokens(x.input_ids[0]), x.word_ids(), tags):
    print(t, w, nmodel.config.id2label[int(g)])


# Searching by Meaning


import html, numpy as np
from sentence_transformers import SentenceTransformer

news = load_dataset("fancyzhx/ag_news", split="test").select(range(1000))
docs = [html.unescape(t) for t in news["text"]]
embedder = SentenceTransformer("all-MiniLM-L6-v2")
D = embedder.encode(docs, normalize_embeddings=True)
print(D.shape, round(float(np.linalg.norm(D[0])), 3))

def search_meaning(query, k=3):
    q = embedder.encode([query], normalize_embeddings=True)[0]
    scores = D @ q
    for i in scores.argsort()[::-1][:k]:
        print(round(float(scores[i]), 2), docs[i][:62])

search_meaning("oil price going up")

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(stop_words="english")
T = tfidf.fit_transform(docs)
def search_words(query, k=3):
    scores = (T @ tfidf.transform([query]).T).toarray().ravel()
    for i in scores.argsort()[::-1][:k]:
        print(round(float(scores[i]), 2), docs[i][:62])

search_words("oil price going up")

search_words("companies cutting jobs"); print()
search_meaning("companies cutting jobs")


# Practice and Review



# What Comes Next
