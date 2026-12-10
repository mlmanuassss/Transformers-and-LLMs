# Chapter 10: Training a Small Language Model from Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter10_training_a_small_language_model_from_scratch/notebook.ipynb)

This folder holds the code for Chapter 10 of *Transformers and Large Language Models*, the eighth book in the
[ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The notebook downloads the Sherlock Holmes stories from Project Gutenberg (about 600 KB) and trains a small GPT from scratch on the CPU. Training is seeded, so on the same library versions the losses match the book; only the times differ.

The code is exactly the book's and runs on the CPU, where the whole notebook takes about 11 minutes after the downloads (measured on two cores, no graphics card).
