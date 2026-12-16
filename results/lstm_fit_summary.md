# LSTM-Fits: Zusammenfassung (lstm_forecasting.ipynb)

Alle 64 `fit()`-Läufe wurden per Early Stopping beendet (max. 50 Epochen, nie erreicht).

- **Early Stopping:** überwacht `val_loss`, `patience=5`, `restore_best_weights=True`. Stop-Epoche = beste Epoche + 5. Die Spalte „Epochen“ ist die Stop-Epoche.
- **loss / val_loss:** Werte der besten Epoche (wiederhergestellte Gewichte).
- **Laufzeit:** Summe der Epochenzeiten in Minuten (ohne Vorhersage danach).
- **Kürzel:** nw = kein Wetter, fam = Frankfurt am Main, 4c = 4-Städte-Durchschnitt, res = Residuallast.

**Gesamt:** ca. 27,1 h Trainingszeit, Ø 23,9 Epochen (min. 10, max. 48). Bester `val_loss`: 0,0544 (`nw_all`, `4c_all`). Schlechtester: 0,5699 (`univar_res`). Längste Laufzeit: `4c` mit 53,9 min, kürzeste: `univar_res` mit 10,0 min.

## Univariant & Multivariant ohne Wetter

| Run | Epochen | Beste Ep. | loss | val_loss | Laufzeit (min) |
|---|---|---|---|---|---|
| univar | 17 | 12 | 0.1181 | 0.1826 | 16.7 |
| nw | 12 | 7 | 0.1212 | 0.1600 | 10.5 |
| nw_holidays | 12 | 7 | 0.0675 | 0.1198 | 10.2 |
| nw_hour | 26 | 21 | 0.0699 | 0.1370 | 23.0 |
| nw_weekday | 13 | 8 | 0.0548 | 0.1164 | 11.8 |
| nw_year | 29 | 24 | 0.0589 | 0.0778 | 26.4 |
| nw_all | 23 | 18 | 0.0373 | 0.0544 | 20.5 |

## Frankfurt-Wetter

| Run | Epochen | Beste Ep. | loss | val_loss | Laufzeit (min) |
|---|---|---|---|---|---|
| fam | 12 | 7 | 0.1093 | 0.2176 | 10.4 |
| fam_holidays | 20 | 15 | 0.0623 | 0.0911 | 17.5 |
| fam_hour | 36 | 31 | 0.0383 | 0.1030 | 33.3 |
| fam_weekday | 19 | 14 | 0.0450 | 0.1194 | 17.8 |
| fam_year | 24 | 19 | 0.0535 | 0.0838 | 21.8 |
| fam_all | 29 | 24 | 0.0279 | 0.0568 | 27.0 |

## 4-Städte-Wetter

| Run | Epochen | Beste Ep. | loss | val_loss | Laufzeit (min) |
|---|---|---|---|---|---|
| 4c | 42 | 37 | 0.0398 | 0.0933 | 53.9 |
| 4c_holidays | 19 | 14 | 0.0597 | 0.1201 | 21.3 |
| 4c_hour | 33 | 28 | 0.0381 | 0.0910 | 39.6 |
| 4c_weekday | 28 | 23 | 0.0324 | 0.1028 | 33.4 |
| 4c_year | 24 | 19 | 0.0753 | 0.0832 | 26.1 |
| 4c_all | 19 | 14 | 0.0385 | 0.0544 | 23.2 |

## Solar

| Run | Epochen | Beste Ep. | loss | val_loss | Laufzeit (min) |
|---|---|---|---|---|---|
| univar_solar | 31 | 26 | 0.0688 | 0.2629 | 35.7 |
| solar (fam) | 48 | 43 | 0.0523 | 0.1249 | 53.4 |
| solar_holidays | 38 | 33 | 0.0556 | 0.1475 | 52.2 |
| solar_hour | 20 | 15 | 0.0673 | 0.2341 | 23.7 |
| solar_weekday | 35 | 30 | 0.0626 | 0.1630 | 39.4 |
| solar_year | 23 | 18 | 0.0630 | 0.1269 | 19.5 |
| solar_all | 18 | 13 | 0.0611 | 0.1032 | 19.1 |
| solar_4c | 39 | 34 | 0.0569 | 0.1279 | 44.0 |
| solar_4c_holidays | 38 | 33 | 0.0546 | 0.1377 | 36.6 |
| solar_4c_hour | 39 | 34 | 0.0548 | 0.1285 | 32.2 |
| solar_4c_weekday | 47 | 42 | 0.0477 | 0.1398 | 39.2 |
| solar_4c_year | 19 | 14 | 0.0642 | 0.1107 | 16.1 |
| solar_4c_all | 14 | 9 | 0.0665 | 0.1206 | 11.7 |

## Wind

| Run | Epochen | Beste Ep. | loss | val_loss | Laufzeit (min) |
|---|---|---|---|---|---|
| univar_wind | 20 | 15 | 0.3684 | 0.3859 | 24.8 |
| wind_fam | 17 | 12 | 0.3466 | 0.3651 | 20.1 |
| wind_fam_holidays | 17 | 12 | 0.3394 | 0.3662 | 18.1 |
| wind_fam_hour | 21 | 16 | 0.3330 | 0.3553 | 30.6 |
| wind_fam_weekday | 17 | 12 | 0.3446 | 0.3632 | 23.2 |
| wind_fam_year | 13 | 8 | 0.3456 | 0.3601 | 14.4 |
| wind_fam_all | 13 | 8 | 0.3295 | 0.3695 | 12.6 |
| wind_4c | 30 | 25 | 0.3046 | 0.3533 | 29.4 |
| wind_4c_holidays | 21 | 16 | 0.3181 | 0.3620 | 19.4 |
| wind_4c_hour | 24 | 19 | 0.3164 | 0.3468 | 22.6 |
| wind_4c_weekday | 18 | 13 | 0.3346 | 0.3605 | 16.5 |
| wind_4c_year | 18 | 13 | 0.3252 | 0.3580 | 20.5 |
| wind_4c_all | 12 | 7 | 0.3339 | 0.3759 | 14.4 |

## Residuallast

| Run | Epochen | Beste Ep. | loss | val_loss | Laufzeit (min) |
|---|---|---|---|---|---|
| univar_res | 10 | 5 | 0.3777 | 0.5699 | 10.0 |
| nw_res | 26 | 21 | 0.2812 | 0.4116 | 25.1 |
| nw_res_holidays | 27 | 22 | 0.2271 | 0.4120 | 27.9 |
| nw_res_hour | 40 | 35 | 0.2079 | 0.3734 | 40.2 |
| nw_res_weekday | 21 | 16 | 0.2374 | 0.4393 | 23.3 |
| nw_res_year | 21 | 16 | 0.2570 | 0.3146 | 27.5 |
| nw_res_all | 17 | 12 | 0.2248 | 0.3264 | 20.0 |
| fam_res | 26 | 21 | 0.2408 | 0.4183 | 31.4 |
| fam_res_holidays | 25 | 20 | 0.2089 | 0.4181 | 29.0 |
| fam_res_hour | 37 | 32 | 0.1809 | 0.3882 | 41.2 |
| fam_res_weekday | 29 | 24 | 0.1618 | 0.3754 | 30.6 |
| fam_res_year | 23 | 18 | 0.2248 | 0.3591 | 24.2 |
| fam_res_all | 14 | 9 | 0.2292 | 0.3481 | 15.0 |
| 4c_res | 24 | 19 | 0.2481 | 0.4272 | 25.4 |
| 4c_res_holidays | 27 | 22 | 0.1985 | 0.4305 | 29.2 |
| 4c_res_hour | 15 | 10 | 0.2871 | 0.4370 | 18.4 |
| 4c_res_weekday | 30 | 25 | 0.1590 | 0.3862 | 36.0 |
| 4c_res_year | 14 | 9 | 0.2779 | 0.3587 | 18.3 |
| 4c_res_all | 17 | 12 | 0.2209 | 0.3243 | 21.7 |
