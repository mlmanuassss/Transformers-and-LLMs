# Chapter 6: Embeddings: From Words to Context

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter06_embeddings_from_words_to_context/notebook.ipynb)

This folder holds the code for Chapter 6 of *Transformers and Large Language Models*, the eighth book in the
[ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The notebook downloads the Tiny Shakespeare text, GPT 2 (about 500 MB), BERT (about 440 MB), the GloVe word vectors through gensim (about 70 MB) and a small sentence embedding model, all on first use.

The code is exactly the book's and runs on the CPU, where the whole notebook takes about 1 minute after the downloads (measured on two cores, no graphics card).
