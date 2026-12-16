# LSTM-Ergebnisse: Zusammenfassung (results/univariate, results/multivariate)

Zusammenfassung aller 65 `*_results.txt`-Dateien. Jede Datei enthält die Testmetriken der Naiven Baseline und des LSTM-Modells.

- **MAE / RMSE:** in MWh. **MAPE / WAPE:** in %.
- **Δ MAE:** relative MAE-Verbesserung des Modells gegenüber der Naiven Baseline (positiv = besser als naiv).
- **MAPE** ist bei Solar (Werte nahe 0) und Residuallast (auch negative Werte) nicht aussagekräftig; dort ist WAPE besser zum Vergleichen geeignet.
- **Kürzel:** nw = kein Wetter, fam = Frankfurt am Main, 4c = 4-Städte-Durchschnitt, res = Residuallast; Suffix = Zusatzfeatures (holidays, hour, weekday, year, all).
- `wind_fam_train` ist eine zusätzliche Datei, die zu keinem Lauf in `lstm_forecasting.ipynb` gehört.

## Univariat

| Run | Datei | MAE | RMSE | MAPE | WAPE | Naiv MAE | Naiv RMSE | Naiv MAPE | Naiv WAPE | Δ MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| univar | univariate_results.txt | 3337.8 | 4317.2 | 6.41 | 6.23 | 3880.6 | 5704.7 | 7.38 | 7.25 | +14.0 % |
| univar_solar | univariate_solar_results.txt | 3801.8 | 6363.6 | 49053098.2 | 38.53 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -80.2 % |
| univar_wind | univariate_wind_results.txt | 5532.5 | 7168.6 | 69.45 | 34.10 | 8397.0 | 10943.7 | 91.53 | 51.76 | +34.1 % |
| univar_res | univariate_res_results.txt | 9104.9 | 11581.7 | 227.7 | 32.38 | 9333.5 | 12112.9 | 137.0 | 33.19 | +2.4 % |

Beste WAPE: **univar** (6.23 %), schlechteste: **univar_solar** (38.53 %).

## Multivariat ohne Wetter

| Run | Datei | MAE | RMSE | MAPE | WAPE | Naiv MAE | Naiv RMSE | Naiv MAPE | Naiv WAPE | Δ MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| nw | multivariate_no_weather_results.txt | 3026.2 | 4055.9 | 5.80 | 5.65 | 3880.6 | 5704.7 | 7.38 | 7.25 | +22.0 % |
| nw_holidays | multivariate_no_weather_holidays_results.txt | 2718.5 | 3548.3 | 5.21 | 5.08 | 3880.6 | 5704.7 | 7.38 | 7.25 | +29.9 % |
| nw_hour | multivariate_no_weather_hour_results.txt | 2791.4 | 3707.4 | 5.33 | 5.21 | 3880.6 | 5704.7 | 7.38 | 7.25 | +28.1 % |
| nw_weekday | multivariate_no_weather_weekday_results.txt | 2686.2 | 3501.0 | 5.17 | 5.02 | 3880.6 | 5704.7 | 7.38 | 7.25 | +30.8 % |
| nw_year | multivariate_no_weather_year_results.txt | 2116.5 | 2907.3 | 4.06 | 3.95 | 3880.6 | 5704.7 | 7.38 | 7.25 | +45.5 % |
| nw_all | multivariate_no_weather_all_results.txt | 1930.9 | 2505.4 | 3.68 | 3.61 | 3880.6 | 5704.7 | 7.38 | 7.25 | +50.2 % |

Beste WAPE: **nw_all** (3.61 %), schlechteste: **nw** (5.65 %).

## Frankfurt-Wetter

| Run | Datei | MAE | RMSE | MAPE | WAPE | Naiv MAE | Naiv RMSE | Naiv MAPE | Naiv WAPE | Δ MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| fam | multivariate_frankfurt_am_main_results.txt | 3514.7 | 4649.9 | 6.85 | 6.56 | 3880.6 | 5704.7 | 7.38 | 7.25 | +9.4 % |
| fam_holidays | multivariate_frankfurt_am_main_holidays_results.txt | 2454.0 | 3189.8 | 4.72 | 4.58 | 3880.6 | 5704.7 | 7.38 | 7.25 | +36.8 % |
| fam_hour | multivariate_frankfurt_am_main_hour_results.txt | 2494.1 | 3409.0 | 4.85 | 4.66 | 3880.6 | 5704.7 | 7.38 | 7.25 | +35.7 % |
| fam_weekday | multivariate_frankfurt_am_main_weekday_results.txt | 2665.6 | 3479.9 | 5.15 | 4.98 | 3880.6 | 5704.7 | 7.38 | 7.25 | +31.3 % |
| fam_year | multivariate_frankfurt_am_main_year_results.txt | 2242.1 | 3002.8 | 4.31 | 4.19 | 3880.6 | 5704.7 | 7.38 | 7.25 | +42.2 % |
| fam_all | multivariate_frankfurt_am_main_all_results.txt | 1915.1 | 2540.7 | 3.65 | 3.58 | 3880.6 | 5704.7 | 7.38 | 7.25 | +50.6 % |

Beste WAPE: **fam_all** (3.58 %), schlechteste: **fam** (6.56 %).

## 4-Städte-Wetter

| Run | Datei | MAE | RMSE | MAPE | WAPE | Naiv MAE | Naiv RMSE | Naiv MAPE | Naiv WAPE | Δ MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| 4c | multivariate_four_cities_results.txt | 2352.3 | 3190.0 | 4.56 | 4.39 | 3880.6 | 5704.7 | 7.38 | 7.25 | +39.4 % |
| 4c_holidays | multivariate_four_cities_holidays_results.txt | 2692.6 | 3522.4 | 5.20 | 5.03 | 3880.6 | 5704.7 | 7.38 | 7.25 | +30.6 % |
| 4c_hour | multivariate_four_cities_hour_results.txt | 2381.4 | 3231.0 | 4.61 | 4.45 | 3880.6 | 5704.7 | 7.38 | 7.25 | +38.6 % |
| 4c_weekday | multivariate_four_cities_weekday_results.txt | 2485.2 | 3272.7 | 4.81 | 4.64 | 3880.6 | 5704.7 | 7.38 | 7.25 | +36.0 % |
| 4c_year | multivariate_four_cities_year_results.txt | 2378.2 | 3232.7 | 4.58 | 4.44 | 3880.6 | 5704.7 | 7.38 | 7.25 | +38.7 % |
| 4c_all | multivariate_four_cities_all_results.txt | 1892.3 | 2497.7 | 3.61 | 3.53 | 3880.6 | 5704.7 | 7.38 | 7.25 | +51.2 % |

Beste WAPE: **4c_all** (3.53 %), schlechteste: **4c_holidays** (5.03 %).

## Solar

| Run | Datei | MAE | RMSE | MAPE | WAPE | Naiv MAE | Naiv RMSE | Naiv MAPE | Naiv WAPE | Δ MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| solar_fam | multivariate_solar_fam_results.txt | 2555.8 | 4386.5 | 36175391.5 | 25.90 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -21.2 % |
| solar_fam_holidays | multivariate_solar_fam_holidays_results.txt | 2889.6 | 4921.0 | 43366635.5 | 29.29 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -37.0 % |
| solar_fam_hour | multivariate_solar_fam_hour_results.txt | 3626.2 | 6004.8 | 47384930.4 | 36.75 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -71.9 % |
| solar_fam_weekday | multivariate_solar_fam_weekday_results.txt | 2985.2 | 5077.1 | 40399692.3 | 30.25 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -41.5 % |
| solar_fam_year | multivariate_solar_fam_year_results.txt | 2746.1 | 4805.4 | 34027192.5 | 27.83 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -30.2 % |
| solar_fam_all | multivariate_solar_fam_all_results.txt | 2575.2 | 4479.1 | 35438834.7 | 26.10 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -22.1 % |
| solar_4c | multivariate_solar_4c_results.txt | 2763.0 | 4814.0 | 32741301.7 | 28.00 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -31.0 % |
| solar_4c_holidays | multivariate_solar_4c_holidays_results.txt | 2845.2 | 4928.0 | 44287980.1 | 28.84 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -34.9 % |
| solar_4c_hour | multivariate_solar_4c_hour_results.txt | 2742.4 | 4752.6 | 35529863.8 | 27.79 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -30.0 % |
| solar_4c_weekday | multivariate_solar_4c_weekday_results.txt | 2832.5 | 4887.8 | 41137897.8 | 28.71 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -34.3 % |
| solar_4c_year | multivariate_solar_4c_year_results.txt | 2697.0 | 4591.7 | 41735192.4 | 27.33 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -27.9 % |
| solar_4c_all | multivariate_solar_4c_all_results.txt | 2819.6 | 4734.6 | 34844023.0 | 28.58 | 2109.2 | 4442.4 | 14889.0 | 21.38 | -33.7 % |

Beste WAPE: **solar_fam** (25.90 %), schlechteste: **solar_fam_hour** (36.75 %).

## Wind

| Run | Datei | MAE | RMSE | MAPE | WAPE | Naiv MAE | Naiv RMSE | Naiv MAPE | Naiv WAPE | Δ MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| wind_fam | multivariate_wind_fam_results.txt | 5318.1 | 6889.5 | 67.39 | 32.78 | 8397.0 | 10943.7 | 91.53 | 51.76 | +36.7 % |
| wind_fam_holidays | multivariate_wind_fam_holidays_results.txt | 5301.4 | 6888.2 | 65.60 | 32.68 | 8397.0 | 10943.7 | 91.53 | 51.76 | +36.9 % |
| wind_fam_hour | multivariate_wind_fam_hour_results.txt | 5227.0 | 6790.0 | 63.78 | 32.22 | 8397.0 | 10943.7 | 91.53 | 51.76 | +37.8 % |
| wind_fam_weekday | multivariate_wind_fam_weekday_results.txt | 5286.1 | 6868.0 | 64.76 | 32.58 | 8397.0 | 10943.7 | 91.53 | 51.76 | +37.0 % |
| wind_fam_year | multivariate_wind_fam_year_results.txt | 5237.1 | 6859.5 | 60.61 | 32.28 | 8397.0 | 10943.7 | 91.53 | 51.76 | +37.6 % |
| wind_fam_all | multivariate_wind_fam_all_results.txt | 5318.3 | 7000.3 | 60.20 | 32.78 | 8397.0 | 10943.7 | 91.53 | 51.76 | +36.7 % |
| wind_fam_train | multivariate_wind_fam_train_results.txt | 4917.3 | 6279.4 | 67.59 | 32.21 | 7709.5 | 10229.8 | 89.38 | 50.50 | +36.2 % |
| wind_4c | multivariate_wind_4c_results.txt | 5182.4 | 6750.7 | 63.70 | 31.95 | 8397.0 | 10943.7 | 91.53 | 51.76 | +38.3 % |
| wind_4c_holidays | multivariate_wind_4c_holidays_results.txt | 5408.4 | 6985.6 | 68.77 | 33.34 | 8397.0 | 10943.7 | 91.53 | 51.76 | +35.6 % |
| wind_4c_hour | multivariate_wind_4c_hour_results.txt | 5263.2 | 6821.0 | 66.84 | 32.44 | 8397.0 | 10943.7 | 91.53 | 51.76 | +37.3 % |
| wind_4c_weekday | multivariate_wind_4c_weekday_results.txt | 5370.5 | 6908.9 | 68.80 | 33.10 | 8397.0 | 10943.7 | 91.53 | 51.76 | +36.0 % |
| wind_4c_year | multivariate_wind_4c_year_results.txt | 5192.1 | 6782.3 | 61.09 | 32.00 | 8397.0 | 10943.7 | 91.53 | 51.76 | +38.2 % |
| wind_4c_all | multivariate_wind_4c_all_results.txt | 5435.6 | 7122.4 | 62.58 | 33.51 | 8397.0 | 10943.7 | 91.53 | 51.76 | +35.3 % |

Beste WAPE: **wind_4c** (31.95 %), schlechteste: **wind_4c_all** (33.51 %).

## Residuallast

| Run | Datei | MAE | RMSE | MAPE | WAPE | Naiv MAE | Naiv RMSE | Naiv MAPE | Naiv WAPE | Δ MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| nw_res | multivariate_no_weather_residual_results.txt | 7688.3 | 9978.2 | 195.3 | 27.34 | 9333.5 | 12112.9 | 137.0 | 33.19 | +17.6 % |
| nw_res_holidays | multivariate_no_weather_residual_holidays_results.txt | 7706.4 | 9854.4 | 192.9 | 27.40 | 9333.5 | 12112.9 | 137.0 | 33.19 | +17.4 % |
| nw_res_hour | multivariate_no_weather_residual_hour_results.txt | 7109.3 | 9048.2 | 168.6 | 25.28 | 9333.5 | 12112.9 | 137.0 | 33.19 | +23.8 % |
| nw_res_weekday | multivariate_no_weather_residual_weekday_results.txt | 7959.6 | 10233.0 | 206.3 | 28.30 | 9333.5 | 12112.9 | 137.0 | 33.19 | +14.7 % |
| nw_res_year | multivariate_no_weather_residual_year_results.txt | 6692.1 | 8541.8 | 158.5 | 23.80 | 9333.5 | 12112.9 | 137.0 | 33.19 | +28.3 % |
| nw_res_all | multivariate_no_weather_residual_all_results.txt | 6734.9 | 8533.3 | 159.7 | 23.95 | 9333.5 | 12112.9 | 137.0 | 33.19 | +27.8 % |
| fam_res | multivariate_frankfurt_residual_results.txt | 7688.6 | 9984.0 | 188.6 | 27.34 | 9333.5 | 12112.9 | 137.0 | 33.19 | +17.6 % |
| fam_res_holidays | multivariate_frankfurt_residual_holidays_results.txt | 7826.7 | 9954.4 | 201.5 | 27.83 | 9333.5 | 12112.9 | 137.0 | 33.19 | +16.1 % |
| fam_res_hour | multivariate_frankfurt_residual_hour_results.txt | 7464.8 | 9495.0 | 163.0 | 26.55 | 9333.5 | 12112.9 | 137.0 | 33.19 | +20.0 % |
| fam_res_weekday | multivariate_frankfurt_residual_weekday_results.txt | 7389.4 | 9360.6 | 157.6 | 26.28 | 9333.5 | 12112.9 | 137.0 | 33.19 | +20.8 % |
| fam_res_year | multivariate_frankfurt_residual_year_results.txt | 7196.3 | 9261.8 | 170.7 | 25.59 | 9333.5 | 12112.9 | 137.0 | 33.19 | +22.9 % |
| fam_res_all | multivariate_frankfurt_residual_all_results.txt | 7113.2 | 9064.1 | 179.3 | 25.29 | 9333.5 | 12112.9 | 137.0 | 33.19 | +23.8 % |
| 4c_res | multivariate_four_cities_residual_results.txt | 7733.6 | 10125.8 | 187.3 | 27.50 | 9333.5 | 12112.9 | 137.0 | 33.19 | +17.1 % |
| 4c_res_holidays | multivariate_four_cities_residual_holidays_results.txt | 7781.9 | 10029.7 | 179.1 | 27.67 | 9333.5 | 12112.9 | 137.0 | 33.19 | +16.6 % |
| 4c_res_hour | multivariate_four_cities_residual_hour_results.txt | 8074.3 | 10251.9 | 194.4 | 28.71 | 9333.5 | 12112.9 | 137.0 | 33.19 | +13.5 % |
| 4c_res_weekday | multivariate_four_cities_residual_weekday_results.txt | 7630.2 | 9808.2 | 166.8 | 27.13 | 9333.5 | 12112.9 | 137.0 | 33.19 | +18.2 % |
| 4c_res_year | multivariate_four_cities_residual_year_results.txt | 7217.4 | 9308.4 | 173.2 | 25.67 | 9333.5 | 12112.9 | 137.0 | 33.19 | +22.7 % |
| 4c_res_all | multivariate_four_cities_residual_all_results.txt | 6765.3 | 8568.3 | 153.8 | 24.06 | 9333.5 | 12112.9 | 137.0 | 33.19 | +27.5 % |

Beste WAPE: **nw_res_year** (23.80 %), schlechteste: **4c_res_hour** (28.71 %).
