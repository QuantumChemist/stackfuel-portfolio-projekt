[![pre-commit.ci status](https://img.shields.io/badge/pre--commit.ci-passing-brightgreen?logo=pre-commit)](https://results.pre-commit.ci/latest/github/QuantumChemist/stackfuel-portfolio-projekt/main)
[![Tests](https://img.shields.io/github/actions/workflow/status/QuantumChemist/stackfuel-portfolio-projekt/unit_tests.yml?branch=main&label=tests&logo=github)](https://github.com/QuantumChemist/stackfuel-portfolio-projekt/actions/workflows/unit_tests.yml) [![codecov](https://codecov.io/gh/QuantumChemist/stackfuel-portfolio-projekt/graph/badge.svg?token=VS9LXOJSCK)](https://codecov.io/gh/QuantumChemist/stackfuel-portfolio-projekt) [![This project supports Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg?logo=python&logoColor=white)](https://python.org/downloads) [![uv package manager](https://img.shields.io/badge/built%20with-uv-green)](https://docs.astral.sh/uv/)

# StackFuel Portfolio Projekt

Idee: Vorhersage des stündlichen Stromverbrauchs für die nächsten 24 h (Day-Ahead-Forecasting), um Netzschwankungen auszugleichen und den EInkauf am Strommarkt zu optimieren.
Multi-Step Forecasting für den deutschen Stromverbruach und die Solar-/Windeinspeisung

- E-Commerce/Beratungsaspekte auch einarbeiten

1. Univariantes LSTM
2. Multivariantes LSTM (ohne Wetterdaten)
3. Multivariantes LSTM (Wetter: nur Frankfurt)
4. Multivariantes LSTM (Wetter: 4-Städte-Schnitt)

Selling Points des Projekts:
- reproduzierbare Forecasting-Pipeline mit Quality-Gates gebaut
- Fehlerrisiko durch Tests/CI reduziert
- End-to-end von Daten bis Modell-Evaluation

## Datenquellen & Lizenzen

Dieses Projekt nutzt öffentlich zugängliche Datenquellen zur Modellierung und Vorhersage der deutschen Netzlast:

* **Stromverbrauchsdaten (Netzlast):**
  Quelle: [Bundesnetzagentur | SMARD.de](https://smard.de)
  Lizenz: [Creative Commons Namensnennung 4.0 International (CC BY 4.0)](https://creativecommons.org)
  *Hinweis: Die Rohdaten wurden zeitlich bereinigt (Zeitumstellungen geglättet) und mit meteorologischen Daten verknüpft.*

* **Historische Wetterdaten & Wetterprognosen:**
  Quelle: [Open-Meteo.com](https://open-meteo.com)
  Lizenz: [Creative Commons Namensnennung 4.0 International (CC BY 4.0)](https://creativecommons.org)


## Grenzen, Erweiterungen und nächste Schritte:
- wie wirkt sich die private Stromerzeugung und direkter Verbrauch (ohne Einspeisung ins Stromnetz) aus?
- meteo Daten weiter verwenden oder DWD nutzen?
- Parallelisierung?
- Finetuning?
- Parity plot für Trainingsdaten
- Target nur mit holidays, hours, weekday, year, all
- Kalendermerkmale (z.B. is_holiday) gehen nur für die vergangenen 168 h ein, nicht für den 24 h Vorhersagezeitraum >>> z.B. per Encoder-Decoder als zusätzliche Eingabe mitgeben
- Netzlast inkl. Pumpsspeicher für noch komplexere Fragestellungen (je nach Kundengruppe)
- eine detaillierte Analyse mit PACF (Partial Auto Correlation Function) plot wie hier https://medium.com/data-science-collective/future-forecasting-of-time-series-using-lstm-a-quick-guide-for-business-leaders-370661c574c9
- Automatisierung!!!
- Solar-/Wind-Anteil Ratio weil Eneuerbare weiter ausgebaut wurden
- Vergleich mit Strombörse

# Literatur
- https://bookdown.org/gmli64/do_a_data_science_project_in_10_days/what-is-this-book.html
