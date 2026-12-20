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

## Run a diagnostic check

### Use a fitted representer

Pass two nonempty batches with the sample axis first. Each batch must use the
same feature shape, dtype, device and backend (NumPy, PyTorch or JAX). Apply
the same transformations and class ordering to both. The check can verify
shapes and dtypes but cannot detect different normalization pipelines.

```python
from probly_diagnose.examples import check_ood, diagnose, plot_ood

comparison = check_ood(model, x_id, x_ood)
print(comparison)
figure = plot_ood(comparison)
figure.savefig("ood.png", dpi=150)

# Alternatively, combine OOD detection and labeled ID evaluation in one call.
result = diagnose(model, (x_id, y_id), metrics=["accuracy", "ece"], x_ood=x_ood, plot=False)
print(result.metrics)  # Classification metrics for ID inputs only
print(result.ood.method.metrics)  # Detection metrics for the combined groups
print(result.ood.delta)  # Method minus baseline
```

Each call predicts once per group. The method and baseline use the same
predictions, even for stochastic predictors. Use inference mode for stateful
models and control any intentional randomness. The suite disables PyTorch
gradient tracking during prediction. It does not change model training mode.
The report marks the training history as unverified. Supplying OOD inputs
alone cannot establish which classes the model saw during training.

### Choose a score

The default `score="auto"` selects the following measures. In `diagnose()`
the equivalent keyword is `ood_score`.

| Prediction from the representer | Default score |
| --- | --- |
| Categorical distribution | Predictive entropy |
| Unweighted sample of categorical distributions | Mutual information |
| Dirichlet distribution | Mutual information |
| Weighted sample of categorical distributions | Entropy of the weighted mean prediction |

For a categorical ensemble with probabilities $p_m$, let $p$ be the mean
probability vector. Predictive entropy is $H(p)$ and mutual information is
$H(p) - \frac{1}{M} \sum_m H(p_m)$. The built-in sample mutual information
gives members equal weight. For weighted samples, use `"predictive_entropy"`
or a weight-aware callable. The confidence baseline is $1 - \max_c p_c$.
A pair of members predicting $(1,0)$ and $(0,1)$ has mean $(0.5,0.5)$,
so its baseline score is 0.5 even though each member is certain.

A custom score receives the original representation once per group. Return
a real, finite vector of shape `(n,)` with higher values for unfamiliar inputs.
For example, the following callable uses the gap between the top two class
probabilities. The score approaches one when those probabilities are close.

```python
import numpy as np
from probly.decider import categorical_from_mean
from probly_diagnose.examples.utils import to_numpy


def margin_uncertainty(representation):
    p = to_numpy(categorical_from_mean(representation).probabilities)
    top = np.sort(p, axis=-1)
    return 1.0 - (top[:, -1] - top[:, -2])


comparison = check_ood(model, x_id, x_ood, score=margin_uncertainty)
```

The method and baseline retain `id_scores` and `ood_scores` for inspection.
The report flags a constant score or AUROC below 0.5. Check the direction
and the chosen groups before interpreting such a result. The check never
reverses a score based on test labels. `better` names the better detector for
each metric on this split. Absolute differences up to `1e-12` count as
numerical ties. This comparison does not test statistical significance.

### Hold out classes before training

Use disjoint training and test sets with one integer label per row.
The callback must train a fresh model using only the supplied rows and seed.
Fit any learned preprocessing on those rows as well. Class IDs are preserved,
so the callback must handle gaps in the labels if necessary.

```python
from probly_diagnose.examples import check_ood_holdout

comparison = check_ood_holdout(
    fit,  # fit(x_train, y_train, seed) returns a fitted probly Representer
    (x_train, y_train),
    (x_test, y_test),
    held_out_classes=(8, 9),
    n_train=500,
    n_id=250,
    n_ood=250,
    seed=42,
)
print(comparison)
```

The check filters the training data before sampling. It assigns each test
row to a group by its original label. Each omitted size keeps the full
eligible group in input order. Smaller draws are uniform without replacement
using three independent random streams from the seed. Changing the training
size leaves both test draws fixed. Sampling must retain every remaining
training class and every requested OOD class. The check also rejects unknown
ID labels and training sets with fewer than two classes. The caller is
responsible for disjoint data sources and for any prior model training.

### Reproduce a small MNIST run

From the repository root, provide a local `mnist.npz` with `x_train`,
`y_train`, `x_test` and `y_test`. The [example](../examples/ood_mnist.py)
flattens the images and trains 16 randomized decision trees on CPU.
The probly representer preserves each tree's predictions. No download is
needed. Omit `--plot` for a text-only run.

```bash
uv run --no-dev --group test python -m probly_diagnose.examples.ood_mnist mnist.npz --seed 42 --n-train 500 --per-group 250 --plot ood.png
```

In a reference run on the standard MNIST split with scikit-learn 1.8.0,
this selected 500 of 48,200 eligible training images, 250 of 8,017 ID test
images and 250 of 1,983 OOD test images.

| Metric | Mutual information | Confidence baseline | Better on this split |
| --- | ---: | ---: | --- |
| AUROC | 0.7577 | 0.7705 | Baseline |
| Average precision | 0.6890 | 0.7263 | Baseline |
| FPR at 95% TPR | 0.6280 | 0.6480 | Mutual information |
| FNR at 95% TPR | 0.0480 | 0.0480 | Tie |

Both detectors found 238 of 250 unfamiliar images at the specified operating
point. Mutual information flagged 157 familiar images and the baseline flagged
162. The baseline ranked better overall. The two comparisons answer different
questions. A threshold selected on this test split describes the experiment.
Select an operational threshold on a separate validation set. Repeat the
experiment across seeds and class choices before generalizing.

The [tests](../../../tests/testing_diagnose/ood) use tiny in-memory examples,
including the six-score calculation below, with no external dataset.

```bash
uv run --no-dev --group test python -m pytest -q tests/testing_diagnose/ood
```

## Worked example with six scores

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

results = evaluate_ood(id_scores, ood_scores, metrics=["auroc", "aupr", "fpr@95%", "fnr@95%"])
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

The example yields **AUROC 0.875**, **average precision 0.833** (rounded),
**FPR at 95% TPR 0.25** and **FNR at 95% TPR 0**. With only two OOD inputs, detecting at least
95% requires detecting both. At a score threshold of 0.60, the ID input with score
0.70 also triggers an alert. That is one false alarm among four ID inputs.
