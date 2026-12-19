# HC3 AI-Generated Text Detection

**Deep Learning Final Project — Alexandria National University**  
Dataset: [Hello-SimpleAI/HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) (English split, `all.jsonl`, CC BY-SA 4.0)

## Overview

End-to-end comparison of recurrent neural networks trained from scratch and pretrained transformer encoders on binary AI-generated text detection (`0` = Human, `1` = ChatGPT):

- **Recurrent baselines (from scratch):** `RNN` (tanh) and `LSTM` with trainable 128-d embeddings and training-split-only vocabularies.
- **Transformer encoders (official models enforced):** `bert-base-uncased` and `roberta-base` with **two-stage fine-tuning**:
  1. **Frozen stage:** encoder frozen, classification head trained.
  2. **Fine-tune stage:** top encoder layers unfrozen, initialized from the best matching trained frozen head weights.
- **Classification heads:** required deep head `768 -> 512 -> 256 -> 128 -> 64 -> 1` (ReLU + Dropout) vs alternative single-layer head `768 -> 1`.
- **Input variants:** `raw` text vs NLTK-preprocessed text (lowercase, punctuation removed, stop words removed, WordNet lemmatisation).
- **Split integrity:** 70/10/20 split stratified by source using union-find connected components over both normalized questions and normalized answers, with explicit zero-leakage assertions.
- **Experimental matrix:** **38 configurations** total across `quick` and `full` profiles.

## Running on Kaggle GPU

1. Upload `notebooks/hc3_ai_text_detection.ipynb` to Kaggle.
2. Enable **Accelerator: GPU (T4 or P100)** and **Internet: On**.
3. Choose the execution profile via `PROFILE` in Cell 2 or environment variable `HC3_PROFILE`:
   - `HC3_PROFILE=smoke` — 200 questions, 2 epochs (fast end-to-end sanity check).
   - `HC3_PROFILE=quick` — 5,000 questions, 3 epochs (full 38-run matrix on a subset).
   - `HC3_PROFILE=full` *(default)* — all eligible questions, 3 epochs (full 38-run matrix).
4. Click **Run All**. Interrupted sessions resume automatically from `hc3_out/tables/results.csv`.

## Repository Layout

```text
.
├── archive/
│   └── dl-hc3-distilbert-cpu.ipynb    # Previous CPU/DistilBERT prototype
├── docs/
│   └── DL_Final_Project_2.pdf         # Project specification brief
├── notebooks/
│   └── hc3_ai_text_detection.ipynb    # Main refactored GPU notebook
├── outputs/
│   ├── figures/                       # Generated plots (.png)
│   ├── splits/                        # Saved split assignments
│   ├── tables/                        # Metrics & results CSVs
│   └── vocab/                         # Saved vocabularies & tokenizer metadata
├── report/
│   └── source/                        # Technical report source files
├── .gitignore
├── README.md
└── requirements.txt
```

## Checkpoints

Large model checkpoints (`*.pt`, `*.safetensors`, `hc3_out/`) are excluded from Git via `.gitignore`.

- **Checkpoints Link:** `[Add Google Drive / Kaggle Dataset link after GPU run]`

## Team Workflow & Branch Conventions

- `main` — stable, reviewed notebook, docs, and final exported metrics/figures.
- `exp/kaggle-gpu-run` — Kaggle GPU execution outputs, updated tables, and figures.
- `docs/technical-report` — technical report drafting and revisions.
