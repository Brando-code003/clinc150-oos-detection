import numpy as np


def evaluate_rejection(y_true, pred_intent, oos_score, budget=0.05, threshold=None):
    """Refuse every example whose oos_score is above a threshold, then score the result.

    y_true      : true labels ("oos" for out-of-scope)
    pred_intent : best in-scope intent the model predicts for each example
    oos_score   : higher = more likely out-of-scope
    budget      : max fraction of supported requests we accept to refuse (0.05 = 5%)
    threshold   : None on validation -> chosen from the budget.
                  On test -> pass the validation threshold (never re-pick it on test).
    """
    y_true = np.asarray(y_true)
    pred_intent = np.asarray(pred_intent)
    oos_score = np.asarray(oos_score)
    is_oos = (y_true == "oos")

    # Validation: the top `budget` of in-scope scores lie above the threshold
    if threshold is None:
        threshold = np.quantile(oos_score[~is_oos], 1 - budget)

    final = np.where(oos_score > threshold, "oos", pred_intent)

    return {
        "threshold": float(threshold),
        "oos_recall": float(np.mean(final[is_oos] == "oos")),
        "in_scope_acc": float(np.mean(final[~is_oos] == y_true[~is_oos])),  # refusals count as errors
        "overall_acc": float(np.mean(final == y_true)),
        "false_reject_rate": float(np.mean(final[~is_oos] == "oos")),
    }


def outcome_counts(y_true, final):
    """Count the 5 outcome cells (OOS = positive class)."""
    y_true = np.asarray(y_true)
    final = np.asarray(final)
    is_oos = (y_true == "oos")
    refused = (final == "oos")
    return {
        "correct_rejection (TP)": int(np.sum(is_oos & refused)),
        "false_acceptance (FN)": int(np.sum(is_oos & ~refused)),
        "false_rejection (FP)": int(np.sum(~is_oos & refused)),
        "correct_intent (TN)": int(np.sum(~is_oos & ~refused & (final == y_true))),
        "wrong_intent (TN)": int(np.sum(~is_oos & ~refused & (final != y_true))),
    }
