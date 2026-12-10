# Chapter 8: Using Pretrained Encoders in Practice

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter08_using_pretrained_encoders_in_practice/notebook.ipynb)

This folder holds the code for Chapter 8 of *Transformers and Large Language Models*, the eighth book in the
[ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The notebook downloads the SST 2 and AG News datasets, DistilBERT, a named entity model and a small sentence embedding model on first use, and fine tunes DistilBERT on the CPU.

The code is exactly the book's and runs on the CPU, where the whole notebook takes about 8 minutes after the downloads (measured on two cores, no graphics card).
