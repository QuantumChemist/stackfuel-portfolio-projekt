[![pre-commit.ci status](https://img.shields.io/badge/pre--commit.ci-passing-brightgreen?logo=pre-commit)](https://results.pre-commit.ci/latest/github/QuantumChemist/stackfuel-portfolio-projekt/main)
[![Tests](https://img.shields.io/github/actions/workflow/status/QuantumChemist/stackfuel-portfolio-projekt/unit_tests.yml?branch=main&label=tests&logo=github)](https://github.com/QuantumChemist/stackfuel-portfolio-projekt/actions/workflows/unit_tests.yml) [![codecov](https://codecov.io/gh/QuantumChemist/stackfuel-portfolio-projekt/graph/badge.svg?token=VS9LXOJSCK)](https://codecov.io/gh/QuantumChemist/stackfuel-portfolio-projekt) [![This project supports Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg?logo=python&logoColor=white)](https://python.org/downloads) [![uv package manager](https://img.shields.io/badge/built%20with-uv-green)](https://docs.astral.sh/uv/)

# StackFuel Portfolio Projekt

Ich habe mich in meinem [StackFuel Portfolio Projekt](https://verify.stackfuel.com/I81xJAqLSWk2zbJX) mit dem Thema LSTMs (Long Short-Term Memory) befasst. Neuronale Netzwerke habe ich beruflich schon in verschiedenen Arten eingesetzt, und nun wollte ich mehr über die Details im Hintergrund erfahren. So habe ich am Ende aus meinen Ergebnissen gelernt, dass zukünftig bekannte Daten wie Kalendermerkmale oder Wettervorhersagen in die Prognose zum Beispiel via Encoder-Decoder-LSTM-Architektur eingebunden werden können. In einem echten Business Case hätte ich allerdings erst mit einer simplen Regression angefangen und mich dann mit Modellen wie Random Forest vorangearbeitet, bis ein zufriedenstellendes Modell gefunden wurde. Für so einen realen Business Case wäre also ein komplexes Modell wie LSTMs eventuell nicht notwendig gewesen.

Meine ursprüngliche Idee war die Vorhersage des stündlichen Stromverbrauchs für die nächsten 24 h (Day-Ahead-Forecasting), um Netzschwankungen auszugleichen und den Einkauf am Strommarkt zu optimieren. Diese Zeitreihenvorhersage sollte per Multi-Step Forecasting für den deutschen Stromverbrauch und die Solar-/Windeinspeisung umgesetzt werden.

Dazu wurden die folgenden Experimente in verschiedenen Variationen umgesetzt und 64 Modelle generiert:
1. univariates LSTM
2. multivariates LSTM (ohne Wetterdaten)
3. multivariates LSTM (Wetter: nur Frankfurt)
4. multivariates LSTM (Wetter: 4-Städte-Schnitt)

Die Selling Points des Vorgehens und der Architektur dieses Repos sind eine reproduzierbare Forecasting-Pipeline mit Quality-Gates, Fehlerrisikominimierung durch Unit Tests/CI und ein End-to-End-Ansatz von den Daten bis zur Modell-Evaluation. Das Modell besteht aus zwei LSTM-Schichten mit je 100 Units und einer Dense-Ausgabeschicht für 24 Werte (Optimizer Adam, Loss MSE, Early Stopping auf `val_loss`). Der Scaler wird nur auf den Trainingsdaten angepasst.

**Was das Projekt nach Ende des Portfolio-Projekts kann:** Ein LSTM bekommt die letzten 168 h (7 Tage) und sagt die nächsten 24 h in einem Schritt voraus. Für den **Stromverbrauch (Netzlast)** schlägt es die naive Day-Ahead-Baseline („gestern wiederholen“) deutlich. Für die **Windeinspeisung** ist das Modell besser als die Baseline, aber noch ungenau. Für die **Solareinspeisung** schlägt das Modell die Baseline **nicht**. Zusätzlich wurde die **Residuallast** ( = Verbrauch − Solar − Wind) prognostiziert.


## Ergebnisse

Trainiert wurden 64 LSTM-Varianten (Zielgröße × Wetterquelle × Zusatzfeatures). Getestet wird auf dem zeitlich letzten Teil der Daten (chronologischer 60/20/20-Split ohne Shuffle). Als Vergleich dient die naive Baseline, die die letzten 24 h wiederholt. Die Metriken sind über alle stündlich verschobenen 24-h-Fenster des Testsets gemittelt, nicht nur über Prognosen zu einer festen Day-Ahead-Uhrzeit.

| Zielgröße | bestes Modell | WAPE Modell | WAPE naiv | MAE Modell | MAE naiv | Δ MAE |
|---|---|---|---|---|---|---|
| Stromverbrauch (Netzlast) | `4c_all` | 3,53 % | 7,25 % | 1.892 MWh | 3.881 MWh | +51 % |
| Windeinspeisung | `wind_4c` | 31,95 % | 51,76 % | 5.182 MWh | 8.397 MWh | +38 % |
| Residuallast | `nw_res_year` | 23,80 % | 33,19 % | 6.692 MWh | 9.334 MWh | +28 % |
| Solareinspeisung | `solar_fam` | 25,90 % | 21,38 % | 2.556 MWh | 2.109 MWh | −21 % |

Kürzel: `4c` = 4-Städte-Wetter, `nw` = kein Wetter, `fam` = Frankfurt am Main, `res` = Residuallast; `all`/`year` = Zusatzfeatures (Kalender- und Zeitmerkmale). Δ MAE ist die relative Verbesserung des MAE gegenüber der Baseline, ein Wert über 0 ist also besser. Solar und Wind gibt es nur in Varianten mit Wetterdaten (und univariat).

"Bestes Modell" bezieht sich auf den niedrigsten WAPE im Testset. Eine Auswahl nach `val_loss` würde bei Wind (`wind_4c_hour`, WAPE 32,44 %) und Solar (`solar_fam_all`, WAPE 26,10 %) andere Varianten wählen, mit fast gleichen Ergebnissen.

**Was auffällt**
- **Last:** Alle multivariaten Modelle schlagen die Baseline. Den größten Gewinn bringen die Zeit-/Kalendermerkmale (ohne Wetter `nw`: WAPE 5,65 %, mit allen Zusatzfeatures `nw_all`: 3,61 %). Mit allen Zusatzfeatures bringt das Wetter kaum noch etwas (`nw_all` 3,61 %, `fam_all` 3,58 %, `4c_all` 3,53 %). Ohne Zusatzfeatures hilft der 4-Städte-Schnitt (`4c` 4,39 % statt `nw` 5,65 %), Frankfurt allein dagegen nicht (`fam` 6,56 %).
- **Wind:** Alle Wind-Modelle sind etwa 35–38 % besser als die Baseline. Der Fehler bleibt mit WAPE von rund 32 % aber hoch.
- **Solar:** Der Tagesgang ist so regelmäßig, dass „gestern wiederholen“ schwer zu schlagen ist. Das LSTM ist bei Solar in allen Varianten schlechter als die Baseline.
- **MAPE:** Bei Solar (Werte nahe 0) und Residuallast (auch negative Werte) ist die MAPE nicht aussagekräftig. Dort wird die WAPE verglichen.

### Beispiele: Was das Modell kann

Jeweils eine 24-h-Prognose (orange) gegen die tatsächlichen SMARD-Werte (blau) für den 30.11.2026, den letzten Tag der Daten. Das ist ein einzelner Beispieltag und kein Durchschnitt.

**Stromverbrauch (`4c_all`):** Der Tagesverlauf wird gut getroffen, mit leichter Unterschätzung am Tag.

![Prognose Stromverbrauch](results/multivariate/multivariate_four_cities_all_predicted_vs_expected.png)

Über das ganze Testset liegen die Vorhersagen eng an der Diagonalen:

![Parity Plot Stromverbrauch](results/multivariate/multivariate_four_cities_all_parity_plot.png)

**Solar (`solar_fam`):** Die Form (Tagesglocke) stimmt, die Spitze wird aber an diesem Tag überschätzt, und nachts gibt es kleine negative Werte.

![Prognose Solar](results/multivariate/multivariate_solar_fam_predicted_vs_expected.png)

**Wind (`wind_4c`):** Der Trend wird nur grob erfasst, der Verlauf über den Tag ist zu glatt.

![Prognose Wind](results/multivariate/multivariate_wind_4c_predicted_vs_expected.png)

**Residuallast (`nw_res_year`):** Der Verlauf passt, das Niveau wird an diesem Tag deutlich unterschätzt.

![Prognose Residuallast](results/multivariate/multivariate_no_weather_residual_year_predicted_vs_expected.png)

### Weitere Auswertung
- [lstm_forecasting.ipynb](lstm_forecasting.ipynb): Training und Auswertung aller Varianten
- [lstm_rerun.ipynb](lstm_rerun.ipynb): Rerun einiger Ergebniserzeugungen, um sich Ergebnisse näher anzuschauen und Plots zu verbessern
- [results-analysis.ipynb](results-analysis.ipynb): Plots zu Epochen, loss, val_loss, Laufzeit, MAE, RMSE, WAPE und MAPE
- [results/lstm_fit_summary.md](results/lstm_fit_summary.md): Zusammenfassung aller 64 Trainingsläufe (Early Stopping, Laufzeit)
- [results/lstm_results_summary.md](results/lstm_results_summary.md): Testmetriken aller Modelle im Vergleich zur Baseline

## Datenquellen & Lizenzen

Dieses Projekt nutzt öffentlich zugängliche Datenquellen zur Modellierung und Vorhersage der deutschen Netzlast:

* **Stromverbrauchsdaten (Netzlast):**
  Quelle: [Bundesnetzagentur | SMARD.de](https://smard.de)
  Lizenz: [Creative Commons Namensnennung 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
  *Hinweis: Die Zeitstempel wurden in UTC vereinheitlicht (wegen der Zeitumstellungen) und mit meteorologischen Daten verknüpft.*

* **Historische Wetterdaten:**
  Quelle: [Open-Meteo.com](https://open-meteo.com)
  Lizenz: [Creative Commons Namensnennung 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)


## Notizen zu Grenzen, Erweiterungen und nächste Schritte:
- Hyperparameter-Optimierung (z.B. Bayesian)
- wie wirkt sich die private Stromerzeugung und direkter Verbrauch (ohne Einspeisung ins Stromnetz) aus?
- meteo Daten weiter verwenden oder DWD nutzen?
- Parallelisierung & Finetuning
- Parity plot für Trainingsdaten
- Target nur mit holidays, hours, weekday, year, all
- Kalendermerkmale (z.B. is_holiday) gehen nur für die vergangenen 168 h ein, nicht für den 24-h-Vorhersagezeitraum >>> z.B. per Encoder-Decoder als zusätzliche Eingabe mitgeben
- Netzlast inkl. Pumpspeicher für noch komplexere Fragestellungen (je nach Kundengruppe)
- eine detaillierte Analyse mit PACF (Partial Auto Correlation Function) plot wie hier https://medium.com/data-science-collective/future-forecasting-of-time-series-using-lstm-a-quick-guide-for-business-leaders-370661c574c9
- Automatisierung!!!
- Vergleich mit Strombörse: Der Einfluss auf Einkaufskosten wurde nicht berechnet. Dafür wäre der Vergleich mit der Strombörse nötig.
- E-Commerce/Beratungsaspekte auch einarbeiten
- Keine Wettervorhersage als Eingabe: Das Wetter geht nur für die vergangenen 168 h ein, nicht für die 24 h der Prognose. Das erklärt vermutlich einen großen Teil der schwachen Solar- und Wind-Ergebnisse. Prognostiziertes Wetter (Open-Meteo bietet auch Vorhersagen) per Encoder-Decoder mitzugeben ist der naheliegendste nächste Schritt.
- Solar besser modellieren: Der Tagesgang ist sehr regelmäßig, und nachts treten kleine negative Prognosen auf. Möglich wären eine Begrenzung auf ≥ 0, die Prognose relativ zur Sonneneinstrahlung oder ein Vergleich mit einer stärkeren Baseline.
- Fehler nur über alle 24 h gemittelt: Wie sich der Fehler über den Vorhersagehorizont (Stunde 1 bis 24) verändert, ist noch nicht ausgewertet.
- Mehr Feature-Engineering: Tag/Nacht, Sommer-/Wintermonate, Solar-/Wind-Anteil (weil die Erneuerbaren in den letzten Jahren ausgebaut wurden)

# Literatur
- https://bookdown.org/gmli64/do_a_data_science_project_in_10_days/what-is-this-book.html
