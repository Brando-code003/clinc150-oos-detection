# COMP 6721 — Week 3 Project Proposal

> **Historical document (Week 3).** This is the approved proposal. The final scope differs in two places (no fine-tuned DistilBERT; no final calibration analysis); both are explained in the final report's limitations section.

**Project title:** Intent Classification with Out-of-Scope Detection on CLINC150

**Project ID:** Custom NLP – CLINC150 out-of-scope detection

**Status:** Approved / retained – minor change (instructor review, Week 3). Condition: label the project "Custom NLP – CLINC150 out-of-scope detection" rather than NLP-1 in the final title/ID, to keep it distinct from the Disaster Tweets projects.

**Student:** Brandon Konan
**Team:** Individual project (one member). Contact person: myself.

---

## 1. Problem statement and task

A task-oriented conversational assistant routes each user utterance to one of a fixed set of supported intents. The standard formulation is closed-set classification: given an utterance, predict its intent label. This formulation has a structural flaw. A softmax classifier distributes probability mass across the known classes only, so an utterance that belongs to none of them is still assigned to the nearest class, often with high confidence. In deployment this is the failure users experience as an assistant confidently doing the wrong thing rather than admitting it did not understand.

This project studies the open-set version of the task: classify an utterance into one of 150 supported intents, **or reject it** as out-of-scope.

- **Input:** a single short English utterance (e.g. *"what's the interest rate on my savings account"*).
- **Output:** one of 150 intent labels, or the decision `out-of-scope`.
- **Assumptions and constraints:** single-turn utterances with no dialogue history or user context; a fixed, known intent inventory; English only; the set of out-of-scope inputs is open and cannot be enumerated at training time.

**Why this is meaningful.** Out-of-scope handling is the difference between an assistant that degrades gracefully and one that fails confusingly, and unlike headline accuracy it is rarely reported. It is also a concrete instance of a general and unsolved problem in applied machine learning — knowing when a model should abstain — which makes it a suitable vehicle for studying calibration and confidence, not only classification accuracy.

## 2. Dataset

**CLINC150** (Larson et al., *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, EMNLP 2019). The dataset was constructed specifically to evaluate out-of-scope prediction rather than closed-set accuracy alone.

- 150 in-scope intents spanning 10 domains (banking, travel, utility, work, small talk, and others).
- 100 training / 20 validation / 30 test utterances per intent — 15,000 / 3,000 / 4,500 in-scope examples.
- Out-of-scope utterances collected separately, including **1,000 in the test split**; the `plus` configuration supplies 250 out-of-scope training examples.
- Predefined official splits, which removes any split-design or leakage risk and makes results directly comparable to published numbers.

**Access and licensing.** Publicly available under **CC BY 3.0**, distributed via the Hugging Face `datasets` hub as `clinc/clinc_oos` and from the authors' repository (`github.com/clinc/oos-eval`). No access request, no restricted data, and nothing that needs to be committed to the repository — the loader downloads it. Attribution to the original paper will be given in the report and README.

## 3. Baseline and planned methods

**Baseline (reference point).** TF-IDF features over word and character n-grams with a linear classifier (logistic regression). Trains on CPU in seconds, establishes closed-set accuracy, and provides class probabilities usable for threshold-based rejection.

**Stronger methods (the comparison).**

1. **Frozen sentence embeddings + linear head** — a pretrained sentence encoder (e.g. `all-MiniLM-L6-v2`) used purely as a feature extractor, with a logistic-regression head trained on the embeddings. CPU-feasible.
2. **Fine-tuned transformer** — DistilBERT or BERT-base with a classification head, fine-tuned on the in-scope training set.

This gives three systems spanning lexical features, frozen pretrained representations, and full fine-tuning, which gives a controlled classical-versus-neural comparison.

**Rejection mechanisms.** Independently of the classifier, the decision to abstain is itself a design choice, and comparing these is the technical core of the project:

- **Maximum softmax probability with a tuned threshold** — the standard confidence baseline.
- **Out-of-scope as an explicit 151st class**, trained on the available out-of-scope training examples.
- **Distance-based rejection** in representation space (distance to class centroids), applicable to the embedding and fine-tuned models.

Crossing three classifiers with the rejection methods yields a controlled grid rather than a single head-to-head comparison, and isolates whether improvements come from the representation or from the rejection rule.

## 4. Evaluation

**Primary metrics.**

- **In-scope accuracy** and **macro-F1** over the 150 intents (macro-F1 because per-intent support is uniform but errors are not).
- **Out-of-scope recall** — the proportion of the 1,000 out-of-scope test utterances correctly rejected.
- **AUROC** for the in-scope vs. out-of-scope decision, which summarises rejection quality without committing to a threshold.
- **Expected calibration error** with reliability diagrams, since the rejection decision depends on confidence being meaningful rather than merely ordered.

**Protocol.** In-scope accuracy and out-of-scope recall trade off directly against each other as the rejection threshold moves, so neither is reported alone. All thresholds are selected **on the validation split only**, then applied unchanged to the test split, and results are reported as out-of-scope recall at a fixed in-scope operating point together with the full threshold sweep. The official splits are used as published; the test split is read once per configuration, after all tuning is complete. All systems are scored by a single shared evaluation module so that every comparison is like-for-like, and all runs are seeded and the seeds recorded.

## 5. Work plan

Individual project — all components are my own responsibility. Planned sequencing:

**Week 3 → Week 8 (checkpoint deliverables)**
1. Repository structure, environment file, README, dataset loading and verification of split sizes.
2. Shared metrics module (accuracy, macro-F1, out-of-scope recall, AUROC, calibration).
3. TF-IDF + logistic regression baseline running end to end, with a first closed-set result.
4. First threshold-based rejection result and the initial threshold-sweep figure.
5. Written interpretation of the preliminary result and at least one identified failure case.

**Week 8 → Week 13 (final submission)**
6. Frozen-embedding model, then the fine-tuned transformer.
7. Full classifier × rejection-method grid under the fixed protocol.
8. Calibration analysis, including temperature scaling as an intervention.
9. Error analysis: per-domain confusion, near-neighbour intent confusions, and qualitative inspection of out-of-scope utterances that received high confidence.
10. Efficiency comparison (training time, inference latency) across the three systems.
11. Report (6–10 pages), final figures and tables, reproducibility packaging, presentation slides.

## 6. Risks and fallback plan

**Risk 1 — GPU availability for fine-tuning.** Fine-tuning a transformer needs accelerator time that may not be reliably available.
*Fallback:* the frozen-embedding model requires no fine-tuning and runs on CPU, and already constitutes a valid "stronger method" against the TF-IDF baseline. If fine-tuning proves impractical the project stands on the classical-versus-frozen-representation comparison, with the fine-tuned tier reported as attempted-and-scoped-out rather than silently dropped.

**Risk 2 — scope creep across rejection methods.** The space of out-of-scope detection techniques is large and it would be easy to keep adding methods at the expense of analysis depth.
*Fallback:* the method set is capped at the three listed above and fixed now. If time becomes tight, the distance-based method is dropped first, leaving a still-complete comparison of threshold-based versus explicit-class rejection. Depth of analysis is prioritised over breadth of methods, consistent with the assessment criteria.

---

**References**

Larson, S., Mahendran, A., Peper, J. J., Clarke, C., Lee, A., Hill, P., Kummerfeld, J. K., Leach, K., Laurenzano, M. A., Tang, L., & Mars, J. (2019). An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction. *Proceedings of EMNLP-IJCNLP 2019*.
