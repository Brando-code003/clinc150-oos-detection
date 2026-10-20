# Week 4 – Project planning

**Project:** Custom NLP – CLINC150 out-of-scope detection
**Title:** Intent Classification with Out-of-Scope Detection on CLINC150
**Status:** Approved (Week 3), minor change: labelled as Custom NLP instead of NLP-1.

## 10. Task in one sentence

Given a single short English utterance, predict which of the 150 supported intents it belongs to, or reject it as out-of-scope (OOS) when it matches none of them.

- **Input:** one user utterance (text), e.g. "what's the interest rate on my savings account".
- **Output:** one of 150 intent labels, or `oos`.
- **Success criterion:** a system that keeps high in-scope accuracy while rejecting more of the 1,000 OOS test utterances than the baseline at the same in-scope operating point (thresholds chosen on validation only).

## 11. Baseline

**TF-IDF (word n-grams) + logistic regression, with rejection by a maximum-softmax-probability threshold.**
It trains on CPU in seconds and gives class probabilities for threshold-based rejection. Every stronger system (frozen sentence embeddings + linear head, then a fine-tuned DistilBERT) must be compared against it with the same metrics and the same splits.

## 12. Evaluation metrics

- **In-scope accuracy and macro-F1** over the 150 intents: the closed-set classification part of the task.
- **OOS recall** (share of the 1,000 OOS test utterances correctly rejected): the rejection part of the task.
- **AUROC (in-scope vs. OOS):** measures how well confidence separates the two groups without picking one threshold.
- **Expected calibration error (ECE):** rejection depends on confidence being meaningful, so calibration matters.

In-scope accuracy and OOS recall trade off as the threshold moves, so they are always reported together (OOS recall at a fixed in-scope accuracy, plus the full threshold sweep).

## 13. Experiment protocol (no tuning on test)

- Use the **official CLINC150 "plus" splits** as published: 15,000 / 3,000 / 4,500 in-scope train / val / test, plus 250 / 100 / 1,000 OOS.
- **Train** on the training split only.
- **Tune everything on validation only:** rejection thresholds, model hyperparameters, temperature scaling.
- **Test is read once per final configuration,** after all choices are fixed.
- All systems are scored by the same `src/metrics.py`, so every comparison is like-for-like.

## 14. Project folder, seeds, environment, results

```
project/
├── README.md
├── requirements.txt          # environment (scikit-learn, pandas, numpy, matplotlib, datasets)
├── data/raw/                 # dataset download location (gitignored)
├── docs/week3_proposal.md
├── src/
│   ├── data.py               # load CLINC150 + verify split sizes
│   ├── metrics.py            # accuracy, macro-F1, OOS recall, AUROC, ECE
│   └── baseline_tfidf.py     # TF-IDF + LR baseline + threshold sweep
└── results/                  # metrics JSON + figures
```

- **Seed:** fixed at `SEED = 42` for every model and any data shuffling; seeds are recorded with each result.
- **Environment:** Python 3 + `requirements.txt`; transformer libraries are added only when the neural models start.
- **Results:** every run writes its metrics and figures to `results/`.

## 15. Next two concrete steps (this week)

1. **Run the data loader and the baseline on the real dataset.** Run `python -m src.data` to confirm the split sizes (15,000 / 3,000 / 4,500 + 250 / 100 / 1,000 OOS), then `python -m src.baseline_tfidf` to get the first closed-set accuracy, the first OOS-recall result and the threshold-sweep figure, and commit them to `results/`.
2. **Implement the frozen-embedding model.** Encode utterances with `all-MiniLM-L6-v2` (no fine-tuning, CPU), train a logistic-regression head, and evaluate it with the same metrics module and threshold rule as the baseline for the first like-for-like comparison.
