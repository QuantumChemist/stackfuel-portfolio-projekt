[![pre-commit.ci status](https://img.shields.io/badge/pre--commit.ci-passing-brightgreen?logo=pre-commit)](https://results.pre-commit.ci/latest/github/QuantumChemist/stackfuel-portfolio-projekt/main)
[![Tests](https://img.shields.io/github/actions/workflow/status/QuantumChemist/stackfuel-portfolio-projekt/unit_tests.yml?branch=main&label=tests&logo=github)](https://github.com/QuantumChemist/stackfuel-portfolio-projekt/actions/workflows/unit_tests.yml) [![codecov](https://codecov.io/gh/QuantumChemist/stackfuel-portfolio-projekt/graph/badge.svg?token=VS9LXOJSCK)](https://codecov.io/gh/QuantumChemist/stackfuel-portfolio-projekt) [![This project supports Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg?logo=python&logoColor=white)](https://python.org/downloads) [![uv package manager](https://img.shields.io/badge/built%20with-uv-green)](https://docs.astral.sh/uv/)

# StackFuel Portfolio Projekt

Ich habe mich in meinem dreiwöchigen [StackFuel Portfolio Projekt](https://verify.stackfuel.com/I81xJAqLSWk2zbJX) mit dem Thema LSTMs (Long Short-Term Memory) befasst. Neuronale Netzwerke habe ich beruflich schon in verschiedenen Arten eingesetzt, und nun wollte ich mehr über die Details im Hintergrund erfahren. So habe ich am Ende aus meinen Ergebnissen gelernt, dass ich zukünftig bekannte Daten wie Kalendermerkmale oder Wettervorhersagen in die Prognose einbinden sollte, zum Beispiel mit einer Encoder-Decoder-LSTM-Architektur. In einem echten Business Case hätte ich allerdings erst mit einer simplen Regression angefangen und mich dann mit Modellen wie Random Forest vorangearbeitet, bis ein zufriedenstellendes Modell gefunden wurde. Für so einen realen Business Case wäre also ein komplexes Modell wie LSTMs eventuell nicht notwendig gewesen.

Meine ursprüngliche Idee war die Vorhersage des stündlichen Stromverbrauchs für die nächsten 24 h (Day-Ahead-Forecasting), um Netzschwankungen auszugleichen und den Einkauf am Strommarkt zu optimieren. Diese Zeitreihenvorhersage sollte per Multi-Step Forecasting für den deutschen Stromverbrauch und die Solar-/Windeinspeisung umgesetzt werden. Zudem werden die erhaltenen Modelle mit einem naiven Baseline-Modell verglichen, das die vorherigen 24 h-Werte verwendet.

Dazu wurden die folgenden Experimente in verschiedenen Variationen umgesetzt und 64 Modelle generiert:
1. univariates LSTM
2. multivariates LSTM (ohne Wetterdaten)
3. multivariates LSTM (Wetter: nur Frankfurt)
4. multivariates LSTM (Wetter: 4-Städte-Schnitt)

Die Selling Points des Vorgehens und der Architektur dieses Repos sind eine reproduzierbare Forecasting-Pipeline mit Quality-Gates, Fehlerrisikominimierung durch Unit Tests/CI und ein End-to-End-Ansatz von den Daten bis zur Modell-Evaluation. Das Modell besteht aus zwei LSTM-Schichten mit je 100 Units und einer Dense-Ausgabeschicht für 24 Werte (Optimizer Adam, Loss MSE, Early Stopping auf `val_loss`). Der Scaler wird nur auf den Trainingsdaten angepasst.

**Was das Projekt nach Ende des Portfolio-Projekts kann:** Ein LSTM bekommt die letzten 168 h (7 Tage) und sagt die nächsten 24 h in einem Schritt voraus. Für den **Stromverbrauch (Netzlast)** schlägt es die naive Day-Ahead-Baseline („gestern wiederholen“) deutlich. Für die **Windeinspeisung** ist das Modell besser als die Baseline, aber noch ungenau. Für die **Solareinspeisung** schlägt das Modell die Baseline **nicht**. Zusätzlich wurde die **Residuallast** ( = Verbrauch − Solar − Wind) prognostiziert.


## Ergebnisse

Trainiert wurden 64 LSTM-Varianten (Zielgröße × Wetterquelle × Zusatzfeatures). Getestet wird auf dem zeitlich letzten Teil der Daten (chronologischer 60/20/20-Split ohne Shuffle). Als Vergleich dient die naive Baseline, die die letzten 24 h wiederholt. Die Metriken sind über alle stündlich verschobenen 24-h-Fenster des Testsets gemittelt, nicht nur über Prognosen zu einer festen Day-Ahead-Uhrzeit.

Als Vergleich steht pro Zielgröße die Variante mit dem niedrigsten `val_loss`, also anhand der Validierungsdaten. Die Werte in der Tabelle zeigen dann, wie gut diese Variante auf den Testdaten ist. Eine endgültige Modellwahl habe ich noch nicht getroffen, dafür sind die Ergebnisse insgesamt noch nicht gut genug.

| Zielgröße | Modell | niedrigste Metrik | val_loss | WAPE Modell | WAPE naiv | MAE Modell | MAE naiv | Δ MAE |
|---|---|---|---|---|---|---|---|---|
| Stromverbrauch (Netzlast) | `4c_all` | `val_loss` + WAPE | 0,054 | 3,5 % | 7,3 % | 1.892 MWh | 3.881 MWh | +51,2 % |
| Residuallast | `nw_res_year` | `val_loss` + WAPE | 0,315 | 23,8 % | 33,2 % | 6.692 MWh | 9.334 MWh | +28,3 % |
| Windeinspeisung | `wind_4c_hour` | `val_loss` | 0,347 | 32,4 % | 51,8 % | 5.263 MWh | 8.397 MWh | +37,3 % |
| Windeinspeisung | `wind_4c` | WAPE | 0,353 | 32,0 % | 51,8 % | 5.182 MWh | 8.397 MWh | +38,3 % |
| Solareinspeisung | `solar_fam_all` | `val_loss` | 0,103 | 26,1 % | 21,4 % | 2.575 MWh | 2.109 MWh | −22,1 % |
| Solareinspeisung | `solar_fam` | WAPE | 0,125 | 25,9 % | 21,4 % | 2.556 MWh | 2.109 MWh | −21,2 % |

Der `val_loss` ist der Fehler (MSE) auf den skalierten Validierungsdaten. Er eignet sich nur zum Vergleich von Varianten derselben Zielgröße, nicht zwischen den Zeilen. Für die Baseline gibt es keinen, deshalb läuft der Vergleich mit ihr über WAPE und MAE.

Kürzel: `4c` = 4-Städte-Wetter, `nw` = kein Wetter, `fam` = Frankfurt am Main, `res` = Residuallast; `all`/`year`/`hour` = Zusatzfeatures (Kalender- und Zeitmerkmale). Δ MAE ist die relative Verbesserung des MAE gegenüber der Baseline, ein Wert über 0 ist also besser. Solar und Wind gibt es nur in Varianten mit Wetterdaten (und univariat).

Bei der Netzlast liegen `4c_all` und `nw_all` beim `val_loss` gleichauf (0,0544). Gezeigt wird `4c_all`; `nw_all` kommt ohne Wetterdaten aus und ist mit WAPE 3,61 % fast genauso gut.

Gegenüber dem Abschlussvortrag habe ich die Ergebnisdarstellung noch erweitert: Die Tabelle zeigt jetzt neben den Test-WAPE-Siegern auch die Varianten mit dem niedrigsten val_loss.

**Was auffällt**
- **Last:** Alle multivariaten Modelle schlagen die Baseline. Den größten Gewinn bringen die Zeit-/Kalendermerkmale (ohne Wetter sinkt der `val_loss` von 0,160 bei `nw` auf 0,054 bei `nw_all`). Mit allen Zusatzfeatures bringt das Wetter kaum noch etwas (`nw_all` 0,054, `fam_all` 0,057, `4c_all` 0,054). Ohne Zusatzfeatures hilft der 4-Städte-Schnitt (`4c` 0,093 statt `nw` 0,160), Frankfurt allein dagegen nicht (`fam` 0,218).
- **Wind:** Alle Wind-Modelle sind etwa 35–38 % besser als die Baseline. Der Fehler bleibt mit WAPE von rund 32 % aber hoch.
- **Solar:** Der Tagesgang ist so regelmäßig, dass „gestern wiederholen“ schwer zu schlagen ist. Das LSTM ist bei Solar in allen Varianten schlechter als die Baseline.
- **MAPE:** Bei Solar (Werte nahe 0) und Residuallast (auch negative Werte) ist die MAPE nicht aussagekräftig. Dort wird die WAPE verglichen.

### Beispiele: Was das Modell kann

Jeweils eine 24-h-Prognose (orange) gegen die tatsächlichen SMARD-Werte (blau) für den 30.11.2026, den letzten Tag der Daten. Das ist ein einzelner Beispieltag und kein Durchschnitt. Hinweis: Die Uhrzeiten an der x-Achse der Plots sind versehentlich noch in UTC.

**Stromverbrauch (`4c_all`):** Der Tagesverlauf wird gut getroffen, mit leichter Unterschätzung am Tag.

![Prognose Stromverbrauch](results/multivariate/multivariate_four_cities_all_predicted_vs_expected.png)

Über das ganze Testset liegen die Vorhersagen eng an der Diagonalen:

![Parity Plot Stromverbrauch](results/multivariate/multivariate_four_cities_all_parity_plot.png)

**Solar (`solar_fam_all`):** Die Tagesglocke und die Spitze werden an diesem Tag gut getroffen. Nachts sagt das Modell aber eine kleine Einspeisung voraus, obwohl es keine gibt.

![Prognose Solar](results/multivariate/multivariate_solar_fam_all_predicted_vs_expected.png)

**Wind (`wind_4c_hour`):** Das Tal in der ersten Tageshälfte und der Anstieg am Nachmittag werden erkannt, aber deutlich gedämpft.

![Prognose Wind](results/multivariate/multivariate_wind_4c_hour_predicted_vs_expected.png)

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
- Parallelisierung, Automatisierung & Finetuning
- Parity plot für Trainingsdaten
- Target nur mit holidays, hours, weekday, year, all
- Kalendermerkmale (z.B. is_holiday) gehen nur für die vergangenen 168 h ein, nicht für den 24-h-Vorhersagezeitraum >>> z.B. per Encoder-Decoder als zusätzliche Eingabe mitgeben
- Netzlast inkl. Pumpspeicher für noch komplexere Fragestellungen (je nach Kundengruppe)
- eine detaillierte Analyse mit PACF (Partial Auto Correlation Function) plot wie hier https://medium.com/data-science-collective/future-forecasting-of-time-series-using-lstm-a-quick-guide-for-business-leaders-370661c574c9
- Vergleich mit Strombörse: Der Einfluss auf Einkaufskosten wurde nicht berechnet. Dafür wäre der Vergleich mit der Strombörse nötig.
- E-Commerce/Beratungsaspekte auch einarbeiten
- Keine Wettervorhersage als Eingabe: Das Wetter geht nur für die vergangenen 168 h ein, nicht für die 24 h der Prognose. Das erklärt vermutlich einen großen Teil der schwachen Solar- und Wind-Ergebnisse. Prognostiziertes Wetter (Open-Meteo bietet auch Vorhersagen) per Encoder-Decoder mitzugeben ist der naheliegendste nächste Schritt.
- Solar besser modellieren: Der Tagesgang ist sehr regelmäßig, und nachts treten kleine negative Prognosen auf. Möglich wären eine Begrenzung auf ≥ 0, die Prognose relativ zur Sonneneinstrahlung oder ein Vergleich mit einer stärkeren Baseline.
- Fehler nur über alle 24 h gemittelt: Wie sich der Fehler über den Vorhersagehorizont (Stunde 1 bis 24) verändert, ist noch nicht ausgewertet.
- Mehr Feature-Engineering: Tag/Nacht, Sommer-/Wintermonate, Solar-/Wind-Anteil (weil die Erneuerbaren in den letzten Jahren ausgebaut wurden)

# Literatur
- https://bookdown.org/gmli64/do_a_data_science_project_in_10_days/what-is-this-book.html
