import numpy as np


def evaluate_rejection(y_true, pred_intent, oos_score, budget=0.05, threshold=None):
    """Refuse the `budget` fraction of in-scope examples with the highest oos_score.

    y_true      : true labels ("oos" for out-of-scope)
    pred_intent : best in-scope intent the model predicts for each example
    oos_score   : higher = more likely out-of-scope
    budget      : max fraction of supported requests we accept to refuse (0.05 = 5%)
    """
    if threshold is None:
        threshold = np.quantile(oos_score[~is_oos], 1 - budget)
    # test: use the one we were given
    final = np.where(oos_score > threshold, "oos", pred_intent)
    y_true = np.asarray(y_true)
    oos_score = np.asarray(oos_score)
    is_oos = (y_true == "oos")

    # Threshold chosen on in-scope examples only: the top `budget` of them get refused
    threshold = np.quantile(oos_score[~is_oos], 1 - budget)          # FIX: 1 - budget
    final = np.where(oos_score > threshold, "oos", pred_intent)

    return {
        "threshold": threshold,
        "oos_recall": np.mean(final[is_oos] == "oos"),
        "in_scope_acc": np.mean(final[~is_oos] == y_true[~is_oos]),  # FIX: ~is_oos = supported requests
    }
