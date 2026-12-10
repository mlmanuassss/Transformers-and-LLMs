# Chapter 15: Vision Language Models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter15_vision_language_models/notebook.ipynb)

This folder holds the code for Chapter 15 of *Transformers and Large Language Models*, the eighth book in the
[ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The photographs ship inside scikit-image, and the notebook downloads CLIP (about 600 MB) and SmolVLM 256M Instruct (about 500 MB) on first use.

The code is exactly the book's and runs on the CPU, where the whole notebook takes about 2 minutes after the downloads (measured on two cores, no graphics card).
