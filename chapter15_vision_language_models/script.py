"""Chapter 15: Vision Language Models -- code from the book, run top to bottom."""



# Images as Tokens


import time, textwrap, torch
import skimage.data as data
from PIL import Image

def show(text):
    print("\n".join(textwrap.fill(line, 80) for line in text.split("\n")))

photos = {"cat": data.chelsea(), "coffee": data.coffee(),
          "rocket": data.rocket(), "motorcycle": data.stereo_motorcycle()[0],
          "galaxies": data.hubble_deep_field()}
photos = {name: Image.fromarray(p) for name, p in photos.items()}
for name, p in photos.items():
    print(f"{name:11} {p.width} x {p.height} pixels")

from transformers import CLIPModel, CLIPProcessor
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

pixels = clip_proc(images=photos["cat"], return_tensors="pt").pixel_values
print("picture fed to CLIP:", tuple(pixels.shape))
with torch.no_grad():
    seen = clip.vision_model(pixel_values=pixels).last_hidden_state
print("what the transformer reads:", tuple(seen.shape))
print(f"{sum(p.numel() for p in clip.parameters()):,} weights")

from transformers import AutoProcessor, AutoModelForImageTextToText
VLM = "HuggingFaceTB/SmolVLM-256M-Instruct"
vlm_proc = AutoProcessor.from_pretrained(VLM)
vlm = AutoModelForImageTextToText.from_pretrained(VLM)

def chat(photo, question):
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": question}]}]
    prompt = vlm_proc.apply_chat_template(messages, add_generation_prompt=True)
    return vlm_proc(text=prompt, images=[photo], return_tensors="pt")

x = chat(photos["cat"], "Describe this picture in one sentence.")
image_tokens = (x.input_ids == vlm.config.image_token_id).sum().item()
print("pieces of the picture:", tuple(x.pixel_values.shape))
print("tokens in the prompt:", x.input_ids.shape[1],
      " of them image tokens:", image_tokens)
print(f"{sum(p.numel() for p in vlm.parameters()):,} weights")


# CLIP: Matching Pictures and Words


captions = ["a photo of a cat", "a photo of a cup of coffee", "a photo of a rocket",
            "a photo of a motorcycle", "a photo of galaxies in space"]
names = list(photos)
inputs = clip_proc(text=captions, images=list(photos.values()),
                   return_tensors="pt", padding=True)
with torch.no_grad():
    out = clip(**inputs)
img, txt = out.image_embeds, out.text_embeds
sim = img @ txt.T
print(tuple(img.shape), tuple(txt.shape))
print("           " + "".join(f"{c.split()[-1]:>11}" for c in captions))
for name, row in zip(names, sim):
    print(f"{name:11}" + "".join(f"{v:11.3f}" for v in row))

def classify(photo, labels):
    inputs = clip_proc(text=labels, images=[photo], return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = clip(**inputs).logits_per_image.softmax(dim=-1)[0]
    for label, p in sorted(zip(labels, probs.tolist()), key=lambda t: -t[1]):
        print(f"  {p:6.3f}  {label}")

print("cat:")
classify(photos["cat"], ["a photo of a tabby cat", "a photo of a lion",
                         "a photo of a tiger", "a photo of a cat toy"])
print("coffee:")
classify(photos["coffee"], ["a cup of coffee", "a cup of tea",
                            "a glass of milk", "a bowl of soup"])

queries = ["something hot to drink", "a vehicle with two wheels", "a pet",
           "something that flies into space", "a sunny beach"]
inputs = clip_proc(text=queries, images=list(photos.values()),
                   return_tensors="pt", padding=True)
with torch.no_grad():
    scores = clip(**inputs).logits_per_text.softmax(dim=-1)
for q, row in zip(queries, scores):
    best = row.argmax().item()
    print(f"{q:33} -> {names[best]:10} {row[best]:.2f}")

classify(photos["coffee"], ["a cup on a saucer", "a saucer on a cup"])


# Describing Images with Captions


def ask(photo, question, max_new_tokens=60):
    x = chat(photo, question)
    out = vlm.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
    return vlm_proc.batch_decode(out[:, x.input_ids.shape[1]:],
                                 skip_special_tokens=True)[0].strip()

for name, p in photos.items():
    start = time.time()
    caption = ask(p, "Describe this picture in one sentence.")
    print(f"{name} ({time.time() - start:.1f} s):")
    show(caption)


# Answering Questions about Images


questions = [("cat", "What colour are the cat's eyes?"),
             ("coffee", "What is on the saucer next to the cup?"),
             ("coffee", "How many cups are in the picture?"),
             ("rocket", "Is this picture taken during the day or at night?"),
             ("motorcycle", "What colour is the motorcycle?"),
             ("motorcycle", "Is there a person in this picture?")]
for name, q in questions:
    print(f"{name}: {q}")
    show("  " + ask(photos[name], q, max_new_tokens=25))


# Practice and Review



# What Comes Next
