# Chapter 12: Fine Tuning LLMs on Your Own Data

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Transformers-and-LLMs/blob/main/chapter12_fine_tuning_llms_on_your_own_data/notebook.ipynb)

This folder holds the code for Chapter 12 of *Transformers and Large Language Models*, the eighth book in the
[ML Manuals](https://github.com/MLManuals) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.
- `pairs.json` -- the 20 preference pairs used for DPO in Section 12.4.

The notebook downloads SmolLM2 135M and its instruct version (about 270 MB each) and the Dolly 15k dataset (about 13 MB), then trains LoRA and DPO on the CPU. The 20 preference pairs are in `pairs.json` in this folder, and the notebook fetches them itself on Colab.

The code is exactly the book's and runs on the CPU, where the whole notebook takes about 14 minutes after the downloads (measured on two cores, no graphics card).
