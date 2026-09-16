# Product Priority AI

An explainable AI framework for product feature prioritization using customer
feedback, product analytics, and business objectives. Senior Seminar
(CSCI 411-412) project, Fisk University.

## Status: in progress (early build)

This repository currently contains the **data preprocessing, theme
extraction, baseline sentiment scoring, and both traditional scoring
methods (RICE and Weighted Scoring)**, running end-to-end on a small
placeholder feedback sample. It does **not** yet include the real dataset,
a pretrained NLP model, the AI-based/hybrid scoring method, or the
dashboard — those are the next steps (see below).

## What's implemented

- `src/preprocessing/clean.py` — loads and cleans raw feedback text
- `src/nlp/theming.py` — TF-IDF + KMeans clustering to group feedback into
  candidate feature themes
- `src/nlp/sentiment.py` — lexicon-based baseline sentiment scorer
  (placeholder until a pretrained transformer model is integrated)
- `src/scoring/rice.py` — RICE scoring formula
- `src/scoring/weighted.py` — weighted-scoring formula
- `run_demo.py` — runs the full pipeline end-to-end on `data/sample/sample_feedback.csv`
- `tests/` — unit tests (9 passing) using Python's built-in `unittest`

## What's simulated (not yet real)

- `data/sample/sample_feedback.csv` is a **hand-written 20-row placeholder**
  used to build and test the pipeline. The real dataset (a public product-review
  dataset such as Kaggle's Consumer Reviews of Amazon Products) has not been
  downloaded yet.
- Business-impact, effort, and confidence values in `run_demo.py` are
  **simulated placeholders**, not real business input, as disclosed in the
  project proposal.
- Sentiment scoring is a small hand-built word list, not yet a pretrained
  model.

## Setup

```bash
pip install -r requirements.txt
python run_demo.py
python -m unittest discover -s tests -v
```

## Next steps

1. Download and integrate the real public feedback dataset.
2. Replace the lexicon sentiment baseline with a pretrained transformer model.
3. Implement the AI-based scoring method (combining NLP signals + business
   inputs) and the explanation generator.
4. Implement the hybrid scoring method.
5. Build the Streamlit dashboard.
