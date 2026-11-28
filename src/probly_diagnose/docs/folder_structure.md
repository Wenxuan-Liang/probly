# Architektur und Ordnerstruktur von `probly_diagnose`

Für `probly_diagnose` empfiehlt sich eine **modulare Architektur mit einer klaren Trennung zwischen Diagnoselogik, Backend-Schnittstelle und Frontend**. Die eigentliche Diagnoselogik sollte auch ohne laufendes Frontend und ohne Webserver verwendbar sein, beispielsweise in einem Jupyter Notebook.

## 1. Vorgeschlagene Ordnerstruktur

```text
probly/
├── src/
│   ├── probly/
│   ├── probly_benchmark/
│   └── probly_diagnose/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── diagnosis.py
│       │   ├── evaluation.py
│       │   └── results.py
│       ├── backend/
│       │   ├── __init__.py
│       │   ├── app.py
│       │   ├── schemas.py
│       │   └── routes/
│       │       ├── __init__.py
│       │       ├── models.py
│       │       ├── datasets.py
│       │       ├── metrics.py
│       │       └── predictions.py
│       └── frontend/
│           ├── components/
│           ├── pages/
│           ├── services/
│           └── assets/
├── tests/
│   └── diagnose/
├── examples/
│   └── diagnose/
│       └── mnist.ipynb
├── docs/
│   └── diagnose/
├── pyproject.toml
└── README.md
```

## 2. Bedeutung der einzelnen Verzeichnisse

| Verzeichnis | Aufgabe |
| --- | --- |
| `core/` | Frameworkunabhängige Diagnoselogik |
| `backend/` | Kommunikation zwischen Frontend und Diagnoselogik |
| `backend/routes/` | API-Endpunkte für unterschiedliche Aufgaben |
| `frontend/` | Grafische Benutzeroberfläche |
| `frontend/components/` | Wiederverwendbare UI-Komponenten, z. B. Diagramme |
| `frontend/pages/` | Einzelne Ansichten des Diagnosewerkzeugs |
| `frontend/services/` | Kommunikation mit der Backend-API |
| `frontend/assets/` | Statische Ressourcen |
| `tests/diagnose/` | Automatisierte Softwaretests |
| `examples/diagnose/` | Anwendungsbeispiele, insbesondere MNIST |
| `docs/diagnose/` | Dokumentation des Diagnosewerkzeugs |

## 3. Spezifische Struktur für die Modelldiagnose

Sobald mehrere Diagnoseverfahren implementiert werden, könnte `core/` weiter untergliedert werden:

```text
core/
├── __init__.py
├── diagnosis.py
├── results.py
├── analysis/
│   ├── __init__.py
│   ├── classification.py
│   ├── calibration.py
│   ├── uncertainty.py
│   ├── prediction_sets.py
│   └── error_analysis.py
└── adapters/
    ├── __init__.py
    └── probly.py
```

| Datei | Aufgabe am Beispiel MNIST |
| --- | --- |
| `diagnosis.py` | Steuerung des gesamten Diagnoseprozesses |
| `results.py` | Einheitliches Datenformat für Diagnoseergebnisse |
| `classification.py` | Accuracy, Konfusionsmatrix |
| `calibration.py` | ECE, Classwise ECE, Reliability Diagram |
| `uncertainty.py` | Untersuchung der Vorhersageunsicherheit |
| `prediction_sets.py` | Coverage, Efficiency |
| `error_analysis.py` | Untersuchung falsch klassifizierter Ziffern |
| `adapters/probly.py` | Anbindung an die bestehenden Probly-Schnittstellen |

Wichtig ist, dass diese Dateien keine bereits in `probly` vorhandenen Metriken neu implementieren, sondern diese aufrufen und ihre Ergebnisse für die Diagnose aufbereiten.

## 4. Zusammenspiel der Komponenten

```mermaid
flowchart TD
    F["Frontend: Benutzeroberfläche, Diagramme, Interaktion"] <-->|HTTP / JSON| B["Backend: API, Validierung, Anfragen"]
    B <-->|Python-Funktionsaufrufe| C["Diagnosis Core: Diagnoselogik und Ergebnisaufbereitung"]
    C <-->|Python-Funktionsaufrufe| P["probly: metrics, method, quantification, representer"]
```

Der Vorteil dieser Architektur besteht insbesondere darin, dass der Diagnosis Core unabhängig vom Backend und Frontend entwickelt und getestet werden kann.

## 5. Weitere sinnvolle Verzeichnisse

| Verzeichnis | Zweck | Priorität |
| --- | --- | --- |
| `config/` | Konfiguration von Diagnoseverfahren | Mittel |
| `visualization/` | Python-basierte Visualisierungen für Notebooks | Hoch |
| `datasets/` | Diagnosespezifische Datenaufbereitung | Mittel |
| `export/` | Export von Diagnoseergebnissen als JSON oder CSV | Später |
| `reports/` | Generierung von Diagnoseberichten | Später |
| `tests/fixtures/` | Kleine, reproduzierbare Testdatensätze | Hoch |

## 6. Technologische Empfehlungen

| Bereich | Technologie |
| --- | --- |
| Diagnoselogik | Python und Probly |
| Backend | FastAPI |
| Datenvalidierung | Pydantic |
| Frontend | React mit TypeScript |
| Interaktive Diagramme | Plotly.js |
| Notebook-Visualisierungen | Plotly oder Matplotlib |
| Softwaretests | pytest |
| Abhängigkeitsverwaltung | uv |

Das bestehende Probly-Repository verwendet bereits `uv` und Ruff. Diese Projektkonventionen sollten beibehalten werden. Sie wurden für diese Markdown-Übertragung nicht erneut überprüft.

Projekt-Repository: <https://github.com/pwhofman/probly>

Bei einem eigenständigen React-Frontend wäre alternativ ein separates Verzeichnis `frontend/` außerhalb von `src/` sinnvoll, da es sich nicht um ein Python-Paket handelt.

## 7. Empfehlung für den unmittelbaren Projektbeginn

Zunächst empfiehlt sich eine bewusst reduzierte Struktur:

```text
src/probly_diagnose/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── diagnosis.py
│   └── results.py
├── backend/
│   ├── __init__.py
│   └── app.py
└── frontend/
```

Als erstes funktionsfähiges MVP (Minimum Viable Product) bietet sich folgende Verarbeitungskette an:

```mermaid
flowchart TD
    A["MNIST-Datensatz (500 Bilder)"] --> B["Trainiertes Klassifikationsmodell"]
    B --> C["Vorhersagen des Modells"]
    C --> D["probly.metrics.accuracy"]
    D --> E["probly_diagnose.core"]
    E --> F["Backend-API"]
    F --> G["Frontend"]
```

Anschließend können sukzessive weitere Metriken, Unsicherheitsrepräsentationen und Visualisierungen ergänzt werden.

**Entscheidend für das SEP ist die Wiederverwendbarkeit:** MNIST sollte lediglich ein Anwendungs- und Testbeispiel sein. Das Diagnosewerkzeug selbst sollte möglichst datensatz-, modell- und frameworkunabhängig funktionieren.

Die vorgeschlagene interne Struktur und die Technologieauswahl sind Architekturvorschläge, keine verbindlichen Vorgaben des Probly-Projekts. Vor der endgültigen Festlegung sollten insbesondere die Frontend-Technologie und die Installierbarkeit von `probly_diagnose` mit den Projektbetreuern abgestimmt werden.
