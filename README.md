# CLINC150 intent classification with out-of-scope detection

Given a short English request, predict one of 150 supported intents or reject it as `oos`.

## Current status — Week 8, October 27, 2026

The data pipeline and two CPU-based experiments are implemented: TF-IDF + logistic regression and frozen MiniLM embeddings + logistic regression. Saved notebook outputs and result files cover training cross-validation and validation analysis. The project is now at the initial comparison stage.

TF-IDF achieves **88.87%** validation intent accuracy before rejection; MiniLM achieves **95.13%**. With validation-selected rejection thresholds, their OOS recall is **44%** and **69%**, respectively, while in-scope accuracy after rejection is **88.20%** and **94.23%**. These operating points use the same relative accuracy-loss rule, but do not match absolute accuracy.

Next: inspect representative errors and compare OOS recall at a common absolute validation accuracy target. Classifier/calibration experiments, the planned DistilBERT fine-tuning experiment, and final test evaluation remain unfinished. Test evaluation is reserved until final settings and thresholds are frozen.

See the [Week 8 checkpoint](docs/checkpoint_week8.md) for the detailed results and remaining schedule, and the [original Week 4 plan](docs/planning_week4.md) for the proposed scope. The current evaluation code lives in the two notebooks; the shared `src/metrics.py` described in the original plan has not been created.

## Experiments

- `src/baseline.ipynb`: TF-IDF + logistic regression, five-fold CV, validation threshold selection, error analysis, AUROC and calibration.
- `src/sentence_embeddings.ipynb`: frozen MiniLM sentence vectors + logistic regression, the same evaluation procedure, and a preliminary comparison.
- `results/baseline/` and `results/embeddings/`: saved metrics, prediction CSVs, and figures. Notebook runs overwrite their respective result files.
- `docs/checkpoint_week8.md`: progress, interpretation, risks, and remaining plan.

## Run from a clean environment

Use Python 3.11. From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r project/requirements.txt
python -m ipykernel install --user --name comp6721 --display-name 'COMP6721'
python project/src/download_embedding_model.py
```

In VS Code, open the notebooks and select the COMP6721 kernel. Restart and Run All in `baseline.ipynb`, then `sentence_embeddings.ipynb`. On this machine the existing `.conda/bin/python` environment also contains the dependencies. No separate execution of `baseline_tfidf.py` is needed.

The downloader fetches the public pretrained model to `project/.cache/models/`, recording its exact revision in `model_revision.json`. Subsequent runs use that revision. The embedding notebook loads cached weights offline. It caches normalized vectors using hashes of the text content, model revision, and settings. Caches are excluded from Git. Embeddings are computed locally on CPU; no dataset sentences are sent to an inference API.

## Dataset

Place the official CLINC150 plus file at `project/data/raw/data_oos_plus.json`. Source: [CLINC150 repository](https://github.com/clinc/oos-eval), file `data/data_oos_plus.json`. Consult the upstream repository for dataset terms and citation. The notebook validates 15,000/3,000/4,500 in-scope train/validation/test examples and 250/100/1,000 OOS examples. Preserve the official splits.

## Evaluation protocol

- Seed 42; five stratified folds on in-scope training examples only.
- TF-IDF is fitted within each CV fold. The pretrained MiniLM encoder remains frozen, so it can encode each sentence once before CV without learning from held-out labels.
- Train each classifier on the full in-scope training split after CV. OOS training examples are unused.
- Choose a threshold using validation only: maximize OOS recall while allowing at most a one-percentage-point decrease from that model's original validation accuracy. Search 201 thresholds from 0 to 1; ties prefer higher in-scope accuracy, then lower threshold.
- Accuracy after rejection uses **all** in-scope examples as denominator; a rejected supported request is a failure.
- Report AUROC with OOS positive and score `1 - maximum intent probability`. ECE uses ten equal-width bins on supported validation requests before rejection.
- The same relative accuracy-loss rule does not ensure the same absolute accuracy across models. For final comparison also evaluate OOS recall at a common absolute in-scope accuracy target chosen on validation.
- Test examples are not evaluated or used for tuning. Validation-selected results are preliminary development estimates. Only 100 OOS validation examples are available.

## External resources and assistance

- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): pretrained sentence representation, Apache-2.0 model license; exact revision saved in `model_revision.json`.
- [Sentence Transformers documentation](https://www.sbert.net/docs/quickstart.html): model loading and encoding API.
- [scikit-learn](https://scikit-learn.org/stable/): TF-IDF, logistic regression, cross-validation and metrics.
- [CLINC150](https://github.com/clinc/oos-eval): dataset and official splits.

Codex assisted with code generation, debugging, execution, and documentation. The student should review the work, understand the experiments, and ensure the final contribution statement and use of assistance comply with the course outline. Repository privacy and the official Moodle submission record must be checked by the student; this work does not submit the checkpoint or change repository visibility.
