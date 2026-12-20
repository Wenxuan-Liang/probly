# A diagnostic suite for uncertainty quantification methods in `probly`

## Project goals

This project aims to extend `probly` with a diagnostic suite written in Python. The suite will help developers evaluate new uncertainty quantification methods and spot unexpected behavior early when they modify existing methods.

The suite will complement `probly_benchmark` with standardized checks designed to run in a few minutes on a laptop without a GPU.

## Diagnostic report

The suite will produce a concise report that lists the checks performed, compares the results with those of baseline methods under the same experimental conditions, and highlights deviations from the expected trends.

## Checks by prediction type

Inspired by scikit-learn’s `check_estimator`, the suite will let developers test a model or method with a single function call. It will select the checks based on how the model or method represents predictions and their uncertainty.

| Prediction representation | Planned checks |
| --- | --- |
| Second-order distributions | Measure classification accuracy and assess calibration using expected calibration error (ECE). For selective prediction, withhold the most uncertain predictions first and track the error rate on the remaining cases. For out-of-distribution (OOD) detection, assess how well the method identifies unfamiliar inputs. For example, exclude entire digit classes from training and test whether the method can distinguish between images of seen and unseen classes. |
| Conformal prediction sets | Compare empirical coverage (the fraction of test images whose prediction sets contain the true digit) with the target coverage. Compute the average number of digit classes per prediction set. |
| Credal sets | Evaluate coverage and efficiency using metrics designed for credal sets. |
| Prediction intervals for regression | Measure the average interval width on a regression task derived from MNIST. For example, rotate digit images by known angles and ask the model to estimate the angle of rotation. |

## Out-of-distribution detection

Use [`check_ood()`](examples/ood.py) with a fitted classification representer
and two groups of test inputs. To run it alongside ordinary ID metrics, pass
`x_ood` to `diagnose()`. For a new training experiment,
[`check_ood_holdout()`](examples/ood_holdout.py) removes entire classes before fitting.

```python
from probly_diagnose.examples import diagnose

report = diagnose(model, (x_id, y_id), metrics=["accuracy", "ece"], x_ood=x_ood, plot=False)
print(report.ood.method.metrics)
```

The [offline MNIST example](examples/ood_mnist.py) trains on 500 images of
digits 0–7. It ranks 250 familiar and 250 held-out test images using mutual
information and a confidence baseline. Run it from the repository root with
a local MNIST archive.

```bash
uv run --no-dev --group test python -m probly_diagnose.examples.ood_mnist mnist.npz --plot ood.png
```

See the [OOD guide](docs/ood_detection.md) for the input format, sampling
options, score selection and interpretation of the results.

## Plausibility checks

Use [`check_plausibility()`](examples/plausibility.py) to compare three freshly
trained classifiers on the same held-out inputs. Ordinary `diagnose()` calls
still evaluate a fitted representer without retraining.

| Check | First fit in the comparison | Second fit in the comparison | Expected change |
| --- | --- | --- | --- |
| Training set size | Clean subset | Full clean set | Lower mean epistemic uncertainty |
| Label noise | Full clean set | Full set with corrupted labels | Higher mean aleatoric uncertainty |

The full clean fit is shared. The callback receives the same seed each time.
It must create a fresh model, control training randomness, and return a
`probly` representer ready for inference. Keep preprocessing and training
settings fixed. Use disjoint training and test samples.

### Example with a local MNIST archive

From a source checkout with the test dependencies installed, place an MNIST
archive with the keys `x_train`, `y_train`, and `x_test` in the working directory.
The example uses 500 training images and 100 test images. It keeps each tree's
class probabilities so `probly` can decompose the ensemble's uncertainty.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from probly.representer import representer
from probly_diagnose.examples import check_plausibility


def fit(x, y, seed):
    trees = [
        DecisionTreeClassifier(splitter="random", max_depth=6, min_samples_leaf=4, random_state=seed + i).fit(x, y)
        for i in range(8)
    ]
    return representer(trees)


with np.load("mnist.npz") as mnist:
    x_train = mnist["x_train"][:500].reshape(500, -1)
    y_train = mnist["y_train"][:500]
    x_test = mnist["x_test"][:100].reshape(100, -1)

report = check_plausibility(fit, (x_train, y_train), x_test, seed=42)
print(report)
```

The default subset keeps half of each class, rounded down with at least one
example per class. The noise experiment changes 20% of the original labels
(rounded down), choosing a different observed class uniformly for each selected
row. The two draws use independent random streams. A setting that removes an
entire class or changes no labels raises an error.

`probly.quantification.decompose()` must provide one finite epistemic and one
finite aleatoric score per test input. For each check, `delta` is the second
mean minus the first. The status is `expected`, `opposite`, or `inconclusive`
when the absolute change is at most `atol` (default `1e-8`). Inspect both means
and repeat with several seeds before drawing conclusions. A single opposite
trend can reflect sampling variation or how the model fits noisy labels.

Run the [focused tests](../../tests/testing_diagnose/plausibility) with
`uv run --no-dev --group test python -m pytest -q tests/testing_diagnose/plausibility`.
The tests use only small in-memory arrays. The CPU tensor test runs when
PyTorch is installed.
