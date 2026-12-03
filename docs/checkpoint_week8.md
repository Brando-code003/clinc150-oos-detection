> **Historical document (Week 8, October 27).** The numbers, notebook names and threshold rule below belong to an earlier pipeline and are superseded by the final results in `../results/final_results.csv` and the final report.

# Week 8 progress checkpoint: CLINC150 intent classification

Updated October 27, 2026. Checkpoint window: October 25-31. Based on Sections 4B and 6 of the supplied COMP6721 Fall 2026 instructions; Moodle remains the official submission record.

## Where the project stands now

The project is at the **Week 8 initial comparison and validation analysis stage**. Dataset loading and the two initial approaches are implemented, and saved results support a preliminary comparison. The next milestone is a controlled OOS comparison at a common absolute in-scope validation accuracy target.

- **Completed locally:** TF-IDF baseline, frozen MiniLM classifier, five-fold training CV, validation threshold selection, error analysis, AUROC, calibration measurements, and saved artifacts.
- **Still to do:** matched-accuracy OOS comparison, further classifier/calibration experiments, planned DistilBERT fine-tuning, final configuration selection, reserved test evaluation, and final report.
- **Scope relative to the Week 4 plan:** the frozen-embedding alternative is now implemented. MiniLM is not fine-tuned, and it does not complete the planned DistilBERT experiment. Evaluation currently lives in the notebooks; the proposed shared `src/metrics.py` module has not been created.

The checkpoint describes local work available for review. It does not establish that the new files have been committed, pushed to GitHub, or submitted through Moodle.

## Problem and methods

Classify a short English request into one of 150 supported intents, or reject it as out of scope. The working baseline is TF-IDF plus logistic regression. The alternative uses frozen all-MiniLM-L6-v2 sentence embeddings and logistic regression. MiniLM is pretrained; this experiment does not fine-tune its parameters.

## Completed evidence

- Working data loader and checks for the official CLINC150 plus splits.
- Both notebooks executed from start to finish with saved outputs.
- Five-fold stratified training cross-validation, seed 42. TF-IDF is learned separately per fold; MiniLM is frozen.
- Full-training fits followed by validation classification, rejection threshold selection, error analysis, AUROC, and calibration.
- Saved prediction CSVs, threshold sweeps, calibration bins, metrics JSON files, and figures in `results/`.
- README with exact setup and run steps, pinned direct dependencies, and a recorded pretrained-model revision.

## Preliminary results

Source artifacts: [baseline metrics](../results/baseline/metrics.json) and [MiniLM metrics](../results/embeddings/metrics.json). Both identify the evaluation split as validation and record `test_evaluated: false`.

| Metric | TF-IDF + LR | Frozen MiniLM + LR |
|---|---:|---:|
| Five-fold CV accuracy | 91.69% | 96.21% |
| CV accuracy SD (percentage points) | 0.46 | 0.26 |
| Validation accuracy before rejection | 88.87% | 95.13% |
| Validation macro-F1 | 0.8882 | 0.9511 |
| Selected threshold | 0.045 | 0.135 |
| Validation accuracy after rejection | 88.20% | 94.23% |
| OOS recall | 44% | 69% |
| Supported-request rejection rate | 2.57% | 2.07% |
| OOS AUROC | 0.8925 | 0.9708 |
| In-scope ECE (ten equal-width bins) | 0.3783 | 0.2867 |

Thresholds maximize OOS recall while allowing at most a one-percentage-point drop from each model's own original validation accuracy. Thus the rule is identical, but absolute post-rejection accuracies are different. Do not describe this as OOS recall at matched absolute accuracy. Validation was used to select these thresholds; these are development results, not final test estimates.

## Interpretation and current limitations

MiniLM improves validation intent accuracy by 6.27 percentage points. It also separates in-scope and OOS requests better by AUROC. At the selected threshold, it still incorrectly accepts 31 of 100 OOS requests, rejects 62 supported requests, and assigns the wrong intent to 111 accepted supported requests. This is meaningful progress beyond setup, but OOS handling remains imperfect.

The baseline error examples include `what is on my to do list` labeled `reminder` but predicted `todo_list`, illustrating confusion between closely related intents. Its high-confidence acceptance of `what's the definition of nuclear engineering` as `definition` illustrates why unsupported examples can resemble a supported intent. Inspect the saved examples alongside the dataset labels; do not assume every label boundary is intuitive.

Calibration remains imperfect for both models. A high classification accuracy does not make confidence a reliable probability of correctness. Only 100 OOS validation examples are available, so one example changes recall by one percentage point. Pretrained-data overlap with CLINC150 has not been audited. CV covers in-scope classification, not end-to-end OOS threshold selection. No final test predictions have been generated.

## Remaining plan and risk management

- Week 8 (Oct 25-31): review and explain the two notebooks, select representative error examples, confirm private repository access and meaningful commits, and submit the progress summary through the instructed channel.
- Week 9 (Nov 1-7): compare OOS recall at a common absolute in-scope accuracy target selected using validation; document which errors improve or remain. Keep this distinct from the current relative-loss rule.
- Week 10 (Nov 8-14): evaluate a small, declared set of classifier or calibration settings. Fit any calibration on a separate training-derived holdout or out-of-fold predictions; do not fit and assess calibration on the same examples.
- Week 11 (Nov 15-21): attempt the planned DistilBERT fine-tuning experiment if compute and time allow. If infeasible, retain the two working approaches and deepen controlled error/calibration analysis; discuss any material scope reduction with the instructor.
- Week 12 (Nov 22-28): freeze final model settings and thresholds, perform the reserved test evaluation once per final configuration, and draft conclusions from those results.
- Week 13 (Nov 29-Dec 5): finish the report, reproducibility package, references, contribution statement, and final repository check.

Risks and fallbacks: compute cost (CPU frozen embeddings already work); download availability (model revision and local cache retained); overfitting validation (limit experiments and reserve test); limited OOS sample size (report counts and uncertainty, avoid unsupported precision); time (prioritize reproducible comparisons over adding models).

## Repository and submission status

Code, results, and run instructions are prepared locally. Repository privacy, sharing with the instructor, commit history, and Moodle submission have not been changed or certified by this work. The course requires meaningful development history; do not present generated results as proof of earlier commits.

Codex assisted with implementation, debugging, execution, and documentation. Review the code and results before presenting, and reflect actual contributions according to the course outline.
