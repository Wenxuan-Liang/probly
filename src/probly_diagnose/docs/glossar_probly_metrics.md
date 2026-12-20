# Public functions in `probly.metrics`

This glossary covers the 14 functions exported by [`probly.metrics`](../../probly/metrics/__init__.py).
The final section shows how these functions fit into the evaluation strategies
described in the [user guide](../../../docs/source/guide/uncertainty/evaluating.rst).

## Classification metrics

| Function | What it measures | How to compare results |
| --- | --- | --- |
| `accuracy` | Fraction of inputs for which the top-ranked class is correct. | Higher is better. Use the same test data and decision rule. |
| `expected_calibration_error` (ECE) | The average absolute gap between confidence in the predicted class and observed accuracy, weighted by the number of predictions in each bin. | Lower is better. Use the same number of confidence bins. |
| `classwise_ece` | Calibration error computed for each class and averaged across all classes. This includes probabilities assigned to classes other than the predicted class. | Lower is better. Use the same classes and number of bins. |
| `roc_auc_score` | How well the scores rank positive examples above negative examples, measured by the area under the ROC curve (AUROC). | Higher is better. Use binary labels and the same definition of the positive class. |
| `average_precision_score` | Average precision (AP), which weights precision at each threshold by the increase in recall. | Higher is better. Use the same positive class and proportion of positive examples. |
| `false_positive_rate` | Fraction of actual negatives predicted as positive. | Lower is better. Apply the same decision threshold before passing in binary predictions. |
| `false_negative_rate` | Fraction of actual positives predicted as negative. | Lower is better. Apply the same decision threshold before passing in binary predictions. |

## Prediction set metrics

| Function | What it measures | Scope and limitations |
| --- | --- | --- |
| `coverage` | Fraction of examples for which the prediction set covers the target. | The coverage rule depends on the type of conformal or credal set. |
| `efficiency` | Average size of a prediction set, such as the number of selected labels or the width of a conformal interval. | Smaller sets are preferable at comparable coverage. Compare representations that use the same definition of size. |
| `average_interval_width` | Mean width of the probability intervals across examples and classes. | Applies to supported credal sets with lower and upper probability bounds. For conformal regression intervals, `efficiency` reports mean width. |
| `convex_hull_coverage` | Fraction of target distributions that lie within the convex hull of the predicted vertices, subject to the specified tolerance. | Requires a supported vertex-based credal set and a target probability distribution for each example. |

## Curve functions and summary scores

A curve shows how performance changes as the decision threshold varies.
A summary score condenses the curve into a single number.

| Curve | Coordinates and thresholds | Summary score |
| --- | --- | --- |
| Receiver operating characteristic (ROC) | `roc_curve()` returns false positive rates (FPR), true positive rates (TPR), and thresholds. | `roc_auc_score()` returns the area under the ROC curve. |
| Precision–recall (PR) | `precision_recall_curve()` returns precision, recall, and thresholds. | `average_precision_score()` returns average precision. |

The general helper `auc(x, y)` integrates a curve using the trapezoidal rule.
For a PR curve, this can give a different value from average precision because
the two calculations use different interpolation rules.

## Other evaluation strategies in the user guide

| Strategy | Typical criteria | What does `probly.metrics` provide? |
| --- | --- | --- |
| Proper scoring rules | Negative log-likelihood (NLL), Brier score | Neither is exported under these names. See `LogLoss` and `BrierLoss` in [`probly.quantification.scoring_rule`](../../probly/quantification/scoring_rule/__init__.py). |
| Calibration | ECE, classwise ECE, reliability diagram | Both ECE functions are available. The [diagnostic plotting module](../examples/plotting.py) draws the reliability diagram. |
| Coverage and set size | Coverage, efficiency | Both are available for supported set representations. |
| Selective prediction | Risk–coverage curve, area under the risk–coverage curve (AURC) | The downstream task is implemented in [`probly.evaluation.selective_prediction`](../../probly/evaluation/selective_prediction/_common.py). |
| [Out-of-distribution (OOD) detection](ood_detection.md) | AUROC, average precision, FPR and FNR at 95% TPR | [`check_ood()`](../examples/ood.py) compares uncertainty with a confidence baseline using [`probly.evaluation.ood`](../../probly/evaluation/ood.py). [`check_ood_holdout()`](../examples/ood_holdout.py) excludes classes before training. |
| Active learning | Learning curve as a function of the labeling budget | The evaluation loop is available in [`probly.evaluation.active_learning`](../../probly/evaluation/active_learning/__init__.py). |
