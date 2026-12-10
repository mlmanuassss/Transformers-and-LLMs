# Transformers and Large Language Models -- Code Companion

This repository holds the code for every chapter of *Transformers and Large Language Models*, the eighth book in the [ML Manuals](https://github.com/MLManuals) series: how attention works and why it changed everything, how transformers read and write language, how to train, sample from and fine tune language models, and how to use, prompt, evaluate and build with real ones, every idea explained in plain English before a line of code.

Each chapter gets its own folder with a runnable Jupyter notebook and an equivalent plain Python script, so you can follow along in Colab, in Jupyter, or from the command line.

## Chapters

| # | Chapter | Open in Colab |
|---|---|---|
| 1 | [The Problem with Sequences](chapter01_the_problem_with_sequences/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter01_the_problem_with_sequences/notebook.ipynb) |
| 2 | [Attention from Scratch](chapter02_attention_from_scratch/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter02_attention_from_scratch/notebook.ipynb) |
| 3 | [The Transformer Block](chapter03_the_transformer_block/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter03_the_transformer_block/notebook.ipynb) |
| 4 | [Building a Tiny Transformer](chapter04_building_a_tiny_transformer/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter04_building_a_tiny_transformer/notebook.ipynb) |
| 5 | [Tokenization](chapter05_tokenization/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter05_tokenization/notebook.ipynb) |
| 6 | [Embeddings: From Words to Context](chapter06_embeddings_from_words_to_context/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter06_embeddings_from_words_to_context/notebook.ipynb) |
| 7 | [BERT and the Encoder Family](chapter07_bert_and_the_encoder_family/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter07_bert_and_the_encoder_family/notebook.ipynb) |
| 8 | [Using Pretrained Encoders in Practice](chapter08_using_pretrained_encoders_in_practice/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter08_using_pretrained_encoders_in_practice/notebook.ipynb) |
| 9 | [GPT and the Decoder Family](chapter09_gpt_and_the_decoder_family/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter09_gpt_and_the_decoder_family/notebook.ipynb) |
| 10 | [Training a Small Language Model from Scratch](chapter10_training_a_small_language_model_from_scratch/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter10_training_a_small_language_model_from_scratch/notebook.ipynb) |
| 11 | [Sampling and Decoding](chapter11_sampling_and_decoding/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter11_sampling_and_decoding/notebook.ipynb) |
| 12 | [Fine Tuning LLMs on Your Own Data](chapter12_fine_tuning_llms_on_your_own_data/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter12_fine_tuning_llms_on_your_own_data/notebook.ipynb) |
| 13 | [Using LLM APIs the Right Way](chapter13_using_llm_apis_the_right_way/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter13_using_llm_apis_the_right_way/notebook.ipynb) |
| 14 | [Prompt Engineering That Actually Works](chapter14_prompt_engineering_that_actually_works/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter14_prompt_engineering_that_actually_works/notebook.ipynb) |
| 15 | [Vision Language Models](chapter15_vision_language_models/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter15_vision_language_models/notebook.ipynb) |
| 16 | [Evaluating Language Models](chapter16_evaluating_language_models/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter16_evaluating_language_models/notebook.ipynb) |
| 17 | [Capstone: Building a Small LLM Application](chapter17_capstone_building_a_small_llm_application/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter17_capstone_building_a_small_llm_application/notebook.ipynb) |

## What's in each folder

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book. Open the Colab badge above and it runs after its first cell installs anything missing.
- `script.py` -- the same code as a plain Python script, with a comment for each section, in case you would rather run it from the command line.
- `README.md` -- what the chapter downloads and roughly how long it takes to run.

## No graphics card needed

Every notebook runs on an ordinary CPU, exactly as the book prints it, because every result in the book was produced on a two core computer with no graphics card. Most chapters finish in a few minutes. The longest are Chapter 10, which trains a small GPT from scratch, Chapter 12, which fine tunes a model with LoRA and DPO, and Chapters 13 to 17, which ask a 1.5 billion weight model many questions. Each chapter's folder says how long it took.

## Chapters 13 to 17: a model server on your own computer

From Chapter 13 the book talks to language models through the same chat completions API that hosted providers use. To keep everything free, the notebooks start a model server on your own computer with `transformers serve` and talk to it through the official `openai` Python library. Chapters 14, 16 and 17 start the server in their first cell. To use a hosted provider instead, change the two lines that create the client, as Chapter 13 explains, and keep your key in an environment variable, never in the notebook.

## Running locally instead of Colab

```
git clone https://github.com/MLManuals/Transformers-and-LLMs.git
cd Transformers-and-LLMs
pip install -r requirements.txt
jupyter notebook
```

## The data and the models

Chapters 1 to 4 build everything from scratch and download nothing. From Chapter 5 the notebooks download what they need on first use: the Tiny Shakespeare and Sherlock Holmes texts, the SST 2, AG News, Dolly 15k and ARC datasets, and pretrained models from the Hugging Face Hub, including GPT 2, BERT, DistilBERT, SmolLM2, Qwen2.5, CLIP and SmolVLM. Nothing needs an account or a key.

Every chapter is self contained. Where a chapter needs something from an earlier one, such as the model server, it sets it up in its own cells, so every notebook here runs on its own from top to bottom.

Where the book's results are random, as in training and sampling, the code fixes the random seed, but different library versions and hardware can still move the last decimal places, so treat the printed numbers in the book as what you should land close to.

## About the book

*Transformers and Large Language Models* assumes everything in *Deep Learning* and follows one idea, attention, from a hand built NumPy version to the language models people use every day. It builds the transformer block and a tiny transformer, explains tokenization and embeddings, puts BERT and pretrained encoders to work, trains a small GPT from scratch, compares the ways of choosing the next token, and fine tunes a model with instruction data, LoRA and DPO. It then turns to real models: talking to them through an API, prompting them well, giving them eyes with vision language models, evaluating them honestly, and closes with a complete project built and measured from an empty notebook. It is the eighth book in the ML Manuals series, after *Python for Machine Learning*, *Mathematics for Machine Learning*, *Data Analysis with Python*, *Machine Learning*, *Advanced Machine Learning*, *Deep Learning* and *Computer Vision*.
