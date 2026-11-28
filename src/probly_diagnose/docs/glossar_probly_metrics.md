# Öffentliche Funktionen in `probly.metrics`

## Klassifikationsmetriken

| Funktion | Bewertet | Interpretation / Vergleich |
| --- | --- | --- |
| `accuracy` | Anteil korrekter Top-1-Vorhersagen | ↑ besser; gleiche Daten und Entscheidungsregel |
| `expected_calibration_error` (ECE) | Konfidenzkalibrierung der vorhergesagten Klasse | ↓ besser; gleiche Bin-Anzahl |
| `classwise_ece` | Kalibrierung über alle Klassen | ↓ besser; gleiche Klassen und Bin-Anzahl |
| `roc_auc_score` | Trennschärfe positiver/negativer Beispiele | ↑ besser; binäre Labels und gleiche positive Klasse |
| `average_precision_score` | Precision-Recall-Qualität | ↑ besser; binäre Aufgabe |
| `false_positive_rate` | Falsch-positive Rate | ↓ besser; gleicher Entscheidungsschwellenwert |
| `false_negative_rate` | Falsch-negative Rate | ↓ besser; gleicher Entscheidungsschwellenwert |

## Prediction-Set-Metriken

| Funktion | Bewertet | Einschränkung |
| --- | --- | --- |
| `coverage` | Anteil abgedeckter Zielwerte | Semantik abhängig vom Conformal-/Credal-Set-Typ |
| `efficiency` | Größe/Kompaktheit der Vorhersagemenge | Nicht ohne Weiteres zwischen Representation-Typen vergleichbar |
| `average_interval_width` | Mittlere Breite von Wahrscheinlichkeitsintervallen | Nur für geeignete Intervall-/Credal-Repräsentationen |
| `convex_hull_coverage` | Zugehörigkeit einer Zielverteilung zur konvexen Hülle | Spezifische vertexbasierte Credal Sets; Verteilungsziele nötig |

**Hilfsfunktionen:** `roc_curve`, `precision_recall_curve`, `auc`.

- **`roc_curve()`**: Gibt die False Positive Rate (FPR), die True Positive Rate (TPR) und die zugehörigen Schwellenwerte (Thresholds) zurück, um die ROC-Kurve darzustellen.
- **`roc_auc_score()`**: Gibt einen einzelnen Wert zurück, der die Fläche unter der ROC-Kurve zusammenfasst.

Analog dazu:

- **`precision_recall_curve()`**: Gibt Precision, Recall und die zugehörigen Schwellenwerte (Thresholds) zurück, um die Precision-Recall-Kurve darzustellen.
- **`average_precision_score()`**: Gibt einen einzelnen Wert zurück, der die Leistung anhand der Precision-Recall-Kurve zusammenfasst.

## 3. Weitere Evaluationsstrategien im User Guide

| Strategie | Typische Kriterien | In `probly.metrics` direkt vorhanden? |
| --- | --- | --- |
| **Proper Scoring Rules** | NLL, Brier Score | Nicht unter diesen Namen exportiert |
| **Calibration** | ECE, Classwise ECE, Reliability Diagram | ECE und Classwise ECE: ja; Diagramm separat |
| **Coverage & Set Size** | Coverage, Efficiency | Ja, für unterstützte Set-Repräsentationen |
| **Selective Prediction** | Risk-Coverage Curve, AURC | Keine gleichnamigen öffentlichen Funktionen |
| **OOD Separation** | AUROC, Average Precision auf ID/OOD-Scores | Allgemeine binäre Metriken vorhanden; OOD-Protokoll separat |
| **Active Learning** | Lernkurve über Label-Budget | Keine eigenständige öffentliche Metrik in dieser Liste |

*„Nicht exportiert“ bedeutet nicht, dass im gesamten probly-Projekt keine entsprechende Funktion existiert; weitere Module sind separat zu prüfen.*
