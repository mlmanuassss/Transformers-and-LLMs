# Chapter 16: Evaluating Language Models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter16_evaluating_language_models/notebook.ipynb)

This folder holds the code for Chapter 16 of *Transformers and Large Language Models*, the eighth book in the
[ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The notebook downloads the ARC Easy questions and loads Qwen2.5 0.5B and 1.5B directly, then starts the same local model server as Chapter 13 for the hallucination and judge experiments.

Model answers are generated with `temperature=0`, so on the same versions of the libraries they repeat exactly. On a different computer, especially on a GPU, a few words or numbers can differ slightly from the book, and timings will differ a lot.

The code is exactly the book's and runs on the CPU, where the whole notebook takes about 13 minutes after the downloads (measured on two cores, no graphics card).
