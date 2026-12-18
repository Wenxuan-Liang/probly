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

## Plausibility checks

For methods that report epistemic and aleatoric uncertainty separately, the suite will run two experiments. Each experiment will vary one factor while keeping the other conditions fixed.

- **Training set size** — Does the mean estimated epistemic uncertainty decrease as the training set grows?
- **Label noise** — Does the mean estimated aleatoric uncertainty increase as more training labels are corrupted?
