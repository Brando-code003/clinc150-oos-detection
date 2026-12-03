# Intent classification with out-of-scope rejection (CLINC150)

A virtual assistant must map a user request to one of **150 supported intents**, and **refuse** requests it does not support ("out-of-scope", OOS).

## Data
`data/raw/data_oos_plus.json`: CLINC150, OOS+ version (Larson et al., 2019), public under CC BY 3.0.
The file is included in this repository (2.4 MB). To download it again from the authors' repository:

```bash
curl -L -o data/raw/data_oos_plus.json https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_oos_plus.json
```

| Split | In-scope | OOS |
|---|---|---|
| train | 15,000 (100 per intent) | 250 |
| val | 3,000 | 100 |
| test | 4,500 | 1,000 |

`data/raw/domains.json` maps the 150 intents to 10 domains.

## Method
- **Models:** majority baseline, TF-IDF + Naive Bayes, TF-IDF + logistic regression, frozen MiniLM sentence embeddings (`all-MiniLM-L6-v2`) + logistic regression. Hyperparameters tuned with 5-fold stratified CV on train.
- **Rejection methods** (score: higher means more likely OOS):
  1. Confidence: `1 - max probability`
  2. Explicit OOS class: train with OOS as a 151st class, score = `P(oos)`
  3. Centroid: cosine distance to the nearest intent centre
- **Threshold:** chosen on validation so that at most 5% of supported requests are refused, then reused unchanged on test.
- **Metrics:** OOS recall, in-scope accuracy (refusals count as errors), overall accuracy, AUROC (OOS = positive class).

## Results on test (run once)

| Method | In-scope acc | OOS recall | AUROC |
|---|---|---|---|
| TF-IDF LR, confidence | 0.896 | 0.637 | 0.929 |
| TF-IDF LR, OOS class | 0.886 | 0.670 | 0.934 |
| MiniLM LR, confidence | 0.927 | 0.715 | 0.949 |
| **MiniLM LR, OOS class (final)** | **0.915** | **0.870** | **0.968** |
| MiniLM LR, centroid | 0.918 | 0.811 | 0.966 |

## How to run
```bash
pip install -r requirements.txt
cd src
jupyter notebook
```
Run the notebooks in order:

| Notebook | What it does |
|---|---|
| `01_data_analysis` | split sizes, OOS share, class balance, overlap check |
| `02_baselines` | majority, Naive Bayes, TF-IDF + LR (CV), rejection methods 1 and 2 |
| `03_embeddings` | MiniLM embeddings + LR (CV), rejection methods 1, 2 and 3 |
| `04_final_test` | frozen settings, one test run, saves `results/` |
| `05_error_analysis` | outcome counts, mistake examples, ROC, trade-off, significance tests, figures |

`src/metrics.py` holds the shared evaluation code. Figures are saved in `docs/figures/`. Seed: 42.

## Report and presentation
- Final report: `report/COMP6721_Project_Report_Brandon_Konan.pdf` (LaTeX source in `report/`)
- Slides: `presentation/` (Beamer source, Overleaf-ready)
- Historical planning documents (proposal, Week 8 checkpoint): `docs/` (see `docs/README.md`)
