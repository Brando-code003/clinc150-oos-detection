# Baseline progress summary

- Five-fold training CV accuracy: 91.69% (SD 0.46 percentage points).
- Validation classification accuracy: 88.87%; macro-F1: 0.8882.
- Validation-selected threshold: 0.045, allowing at most a one-percentage-point accuracy drop.
- Accuracy after rejection: 88.20%.
- OOS recall: 44.00%; supported-request rejection rate: 2.57%.
- OOS AUROC: 0.8925; in-scope ECE (10 equal-width bins): 0.3783.

## Interpretation and limitations
The baseline classifies many supported requests correctly, but at this operating point it still accepts 56 of 100 unsupported validation requests. Increasing the threshold improves OOS recall at the expense of supported requests. Confidence calibration should be considered separately from classification accuracy.

The threshold was selected and reported on the same validation set. There are only 100 OOS validation examples, so each example changes OOS recall by one percentage point. These are development results, not final test performance. Cross-validation evaluates in-scope classification only.

## Remaining project work
Start the frozen sentence-embedding model in a separate notebook and compare using the same splits, metrics, and operating-point rule. Inspect individual errors and document observations. Consider calibration and the planned DistilBERT experiment later. Freeze choices before final test evaluation. Prepare the checkpoint progress summary and repository review; the stronger method has not yet been implemented here.
