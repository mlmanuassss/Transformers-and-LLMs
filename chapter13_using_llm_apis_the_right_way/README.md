# Chapter 13: Using LLM APIs the Right Way

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter13_using_llm_apis_the_right_way/notebook.ipynb)

This folder holds the code for Chapter 13 of *Transformers and Large Language Models*, the eighth book in the
[ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The notebook starts a local model server with `transformers serve`, which downloads Qwen2.5 1.5B Instruct (about 3 GB) and Qwen2.5 0.5B Instruct (about 1 GB) the first time they are asked for. The code talks to it through the official `openai` library, so it works with a hosted provider by changing `base_url` and `api_key`.

Model answers are generated with `temperature=0`, so on the same versions of the libraries they repeat exactly. On a different computer, especially on a GPU, a few words or numbers can differ slightly from the book, and timings will differ a lot.

The code is exactly the book's and runs on the CPU, where the whole notebook takes about 2 minutes after the downloads (measured on two cores, no graphics card).
