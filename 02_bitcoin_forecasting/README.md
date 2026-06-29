# Bitcoin Data Analysis — Time Series & Forecasting

Progetto universitario per il corso di **Data Science** — Università Politecnica delle Marche,
Corso di Laurea Magistrale in Ingegneria Informatica e dell'Automazione (A.A. 2025-2026).

Analisi e forecasting della variazione giornaliera del prezzo del Bitcoin (Close - Open) tramite modelli statistici per serie temporali, su uno storico di circa 9 anni (2014–2023).

---

## Obiettivi

- **EDA e decomposizione STL** per identificare trend, stagionalità settimanale ed eteroschedasticità
- **Verifica della stazionarietà** tramite test Augmented Dickey-Fuller (ADF)
- **Analisi ACF/PACF** per la selezione dei parametri ARIMA
- **Modello baseline ARIMA(1,0,1)** e confronto con ARIMA(0,0,0)
- **Modello esteso SARIMAX** con volume di scambio come variabile esogena e stagionalità settimanale
- **Downsampling mensile** e rimodellazione sulla serie aggregata

---

## Dataset

Fonte: [Kaggle — Bitcoin Daily Prices 2014–2023](https://www.kaggle.com/)

~3.393 osservazioni giornaliere. Campi principali: `Date`, `Open`, `Close`, `High`, `Low`, `Volume`, medie mobili (MA_7, MA_30, MA_90), volatilità e variabili temporali derivate.

La variabile target `Diff = Close - Open` rappresenta la variazione netta intra-giornaliera ed è stata generata in fase di preprocessing.

---

## Struttura del progetto

```
02_bitcoin_forecasting/
│
├── Bitcoin_Price_Dataset_2014_2023.csv   # Dataset originale
├── requirements.txt
│
├── PreProcessing.py          # ETL: indicizzazione temporale, forward fill, generazione Diff
├── STLdecomposition.py       # Decomposizione STL (stagionalità 7 giorni)
├── Stazionarieta_ACF_PACF.py # Test ADF, grafici ACF e PACF
├── confronto_ARIMA.py        # Confronto ARIMA(0,0,0) vs ARIMA(1,0,1) su AIC/BIC
├── Modello_ARIMA.py          # Training, diagnostica residui e valutazione sul test set
├── Modello_SARIMAX.py        # Modello esteso con volume esogeno e stagionalità settimanale
└── downsampling.py           # Aggregazione mensile, STL, ADF e ARIMA sulla serie mensile
```

---

## Risultati principali

| Modello | Granularità | MAE | RMSE | R² |
|---|---|---|---|---|
| ARIMA(0,0,0) | Giornaliera | 410.87 USD | 629.13 USD | -0.0023 |
| ARIMA(1,0,1) | Giornaliera | 410.91 USD | 629.13 USD | -0.0023 |
| SARIMAX | Giornaliera | 411.83 USD | 629.16 USD | -0.0096 |
| ARIMA(1,0,1) | Mensile | 89.58 USD | 112.53 USD | -0.1465 |

I valori negativi di R² confermano che la serie è dominata da shock imprevedibili (eteroschedasticità, rumore non lineare) che i modelli lineari non riescono a catturare — risultato coerente con la teoria dei mercati efficienti e base metodologica per estensioni verso modelli non lineari (LSTM, GARCH).

---

## Come eseguire

```bash
pip install -r requirements.txt
```

Eseguire gli script nell'ordine seguente:

1. `PreProcessing.py` — genera `bitcoin_time_series_preprocessed.csv`
2. `STLdecomposition.py`
3. `Stazionarieta_ACF_PACF.py`
4. `confronto_ARIMA.py`
5. `Modello_ARIMA.py`
6. `Modello_SARIMAX.py`
7. `downsampling.py`

---

## Tecnologie

Python · pandas · numpy · statsmodels · scikit-learn · matplotlib · seaborn
