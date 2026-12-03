# StackFuel Portfolio Projekt

Idee: Vorhersage des stündlichen Stromverbrauchs für die nächsten 24 h (Day-Ahead-Forecasting), um Netzschwankungen auszugleichen und den EInkauf am Strommarkt zu optimieren.
Multi-Step Forecasting für den deutschen Stromverbruach und die Solar-/Windeinspeisung

- E-Commerce/Beratungsaspekte auch einarbeiten

1. Univariantes LSTM
2. Multivariantes LSTM (ohne Wetterdaten)
3. Multivariantes LSTM (Wetter: nur Frankfurt)
4. Multivariantes LSTM (Wetter: 4-Städte-Schnitt)

- Unittests zur Überprüfung der Implementation

## Datenquellen & Lizenzen

Dieses Projekt nutzt öffentlich zugängliche Datenquellen zur Modellierung und Vorhersage der deutschen Netzlast:

* **Stromverbrauchsdaten (Netzlast):**  
  Quelle: [Bundesnetzagentur | SMARD.de](https://smard.de)  
  Lizenz: [Creative Commons Namensnennung 4.0 International (CC BY 4.0)](https://creativecommons.org)  
  *Hinweis: Die Rohdaten wurden zeitlich bereinigt (Zeitumstellungen geglättet) und mit meteorologischen Daten verknüpft.*

* **Historische Wetterdaten & Wetterprognosen:**  
  Quelle: [Open-Meteo.com](https://open-meteo.com)  
  Lizenz: [Creative Commons Namensnennung 4.0 International (CC BY 4.0)](https://creativecommons.org)


## ToDos:
- schauen ob es auf smard.de noch einen Weg gibt, den Datensatz mit expliziter Solar- und Windenergieeinspeisung zu generieren
- EDA überarbeiten bezüglich der Handhabung der Zeitumstellung
- Daten von genau 5 Jahren runterladen
- pre-commit hook ausetzen
- unit tests schreiben