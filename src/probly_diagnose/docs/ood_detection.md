# Out-of-distribution detection in `probly_diagnose`

**Does the model assign higher uncertainty scores to unfamiliar inputs than to familiar ones?**

For an out-of-distribution (OOD) check, each input belongs to one of two groups.
In-distribution (ID) inputs come from the reference distribution. OOD inputs
come from a different distribution specified for the experiment. The group
determines the binary detection target.

## Example with MNIST

Train a classifier on digits 0–7. Reserve digits 8 and 9 before training.
Use fresh test images for both groups.

| Test input | Model prediction | Detection target | Interpretation |
| --- | --- | --- | --- |
| A 7 | 7 | ID (0) | The model recognizes a familiar digit correctly. |
| A 7 | 1 | ID (0) | The model makes a classification error on a familiar digit. |
| A 9 | 7 | OOD (1) | The digit belongs to a class excluded from training. A high uncertainty score would help flag it. |

**A misclassified 7 is still an ID example.** Use the original digit labels
to measure classification accuracy on ID inputs. Use group membership to
measure OOD detection across both groups.

The same check can use two independently supplied groups. For example, a
study of image corruption could compare clean and noisy images of the same
digits. In that experiment, the classes stay the same while
image quality changes.

## What `probly` already provides

| Component | Available functionality |
| --- | --- |
| [`probly.quantification`](../../probly/quantification/__init__.py) | For supported second-order representations, `mutual_information()` produces an uncertainty score. `max_probability_complement_of_expected()` provides a confidence baseline. |
| [`probly.evaluation.ood`](../../probly/evaluation/ood.py) | `evaluate_ood(id_scores, ood_scores)` takes one score per input in each group and returns a dictionary with AUROC by default. The `metrics` argument selects additional measures. |
| [`probly.metrics`](../../probly/metrics/__init__.py) | `roc_curve()` and `precision_recall_curve()` compute the coordinates and thresholds needed for the two curves. |
| [`probly.plot`](../../probly/plot/ood.py) | `plot_histogram()` compares the two score distributions. `plot_roc_curve()` and `plot_pr_curve()` draw the curves from their coordinates and summary scores. |
| [`probly_benchmark`](../../probly_benchmark/ood_detection.py) | The benchmark collects uncertainty scores for ID and OOD data separately and passes both arrays to `evaluate_ood()`. |

### How to read the results

OOD is the positive class (1). Larger scores must indicate stronger evidence
for OOD. For a confidence score between 0 and 1, use `1 - confidence` when
high confidence indicates a familiar input.

| Metric key | Question | Preferred direction |
| --- | --- | --- |
| `auroc` | How often does a randomly chosen OOD input score higher than a randomly chosen ID input, counting ties as half a success? | Higher. A random ranking has expected AUROC 0.5. |
| `aupr` | How precise are OOD alerts as recall increases? The implementation computes average precision using `average_precision_score()`. | Higher. Keep the OOD fraction fixed when comparing methods. |
| `fpr@95%` | What fraction of ID inputs trigger false alarms at the first threshold that detects at least 95% of OOD inputs? | Lower at the same target detection rate. |
| `fnr@95%` | What fraction of OOD inputs does the detector miss at that threshold? | Lower. This equals one minus the achieved true positive rate. |

Both `fpr` and `fnr` accept a target true positive rate (TPR).
For example, `fpr@0.95` and `fpr@95%` are equivalent. The 95% refers to
the share of OOD inputs detected. The score threshold depends on the data.

## Worked example using the existing API

The following six scores are illustrative. They let you check the evaluation
and plotting functions without training a model or downloading a dataset.

```python
import matplotlib.pyplot as plt
import numpy as np

from probly.evaluation.ood import evaluate_ood
from probly.metrics import precision_recall_curve, roc_curve
from probly.plot import plot_histogram, plot_pr_curve, plot_roc_curve

id_scores = np.array([0.05, 0.10, 0.20, 0.70])
ood_scores = np.array([0.60, 0.90])

results = evaluate_ood(id_scores, ood_scores, metrics=["auroc", "aupr", "fpr@95%"])
print(results)

# The curves use the same scores and the same positive class as evaluate_ood.
labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
scores = np.concatenate([id_scores, ood_scores])
fpr, tpr, _ = roc_curve(labels, scores)
precision, recall, _ = precision_recall_curve(labels, scores)

plot_histogram(id_scores, ood_scores)
plot_roc_curve(fpr, tpr, auroc=results["auroc"], fpr95=results["fpr@95%"])
plot_pr_curve(recall, precision, aupr=results["aupr"])
plt.show()
```

The example yields **AUROC 0.875**, **average precision 0.833** (rounded)
and **FPR at 95% TPR 0.25**. With only two OOD inputs, detecting at least
95% requires detecting both. At a score threshold of 0.60, the ID input with score
0.70 also triggers an alert. That is one false alarm among four ID inputs.

## What remains for `probly_diagnose`

In the [reviewed development version](https://github.com/Wenxuan-Liang/probly/commit/77849c0704fafd4de29f43773a83fefbf8ac2ffe),
[`diagnose()`](../examples/diagnose.py) accepts one labeled test set. Its
[plotting helpers](../examples/plotting.py) already use the ROC and PR plots.
The proposed extension would connect the existing functions in one reproducible
diagnostic check.

1. **Define the groups.** Accept separate ID and OOD inputs or provide a reproducible class split before training. Record which classes were excluded and how the groups were sampled.
2. **Check the inputs.** Require two nonempty groups with compatible preprocessing. For a class holdout, check the training labels for excluded classes when available. If training history is unknown, mark the holdout as unverified.
3. **Choose a compatible score.** Select an uncertainty measure based on the representation. For example, use mutual information for a supported ensemble of categorical predictions.
4. **Validate and evaluate the scores.** Obtain one finite score per input, check the score direction, and call `evaluate_ood()` on the two score vectors.
5. **Compare against a baseline.** On the same predictions, average the class probabilities across ensemble members, then subtract the largest mean probability from one. Evaluate this baseline on the same groups.
6. **Report the comparison.** Show the sample counts, score definition, method and baseline values, and differences. Reuse the histogram and curve plots. State which method performed better on this split and flag constant or potentially reversed scores.
