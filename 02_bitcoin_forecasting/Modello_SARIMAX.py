import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configurazione stile grafico
sns.set_theme(style='whitegrid')

# 1. CARICAMENTO DATI
df = pd.read_csv("bitcoin_time_series_preprocessed.csv", parse_dates=['Date'], index_col='Date')
df = df.dropna()

# Definizione della variabile dipendente (Target) e della variabile esogena (Esog)
target_series = df['Diff']
exog_series = df['Volume']

print("--- 1. PREPARAZIONE DEL DATASET MULTIVARIATO ---")
# Train/Test Split Cronologico (15% per il Test Set)
test_size = int(len(target_series) * 0.15)

train_target = target_series.iloc[:-test_size]
test_target = target_series.iloc[-test_size:]

train_exog = exog_series.iloc[:-test_size]
test_exog = exog_series.iloc[-test_size:]

print(f"Dimensione Training Set: {len(train_target)} campioni")
print(f"Dimensione Test Set: {len(test_target)} campioni")


print("\n--- 2. ADDESTRAMENTO MODELLO SARIMAX ---")
# Parametrizzazione del modello SARIMAX:
# - order=(1, 0, 1): Manteniamo la struttura base ARIMA testata in precedenza per coerenza comparativa.
# - seasonal_order=(1, 0, 1, 7): Inseriamo una componente stagionale autoregressiva e a media mobile con periodicità settimanale (7 giorni).
# - exog=train_exog: Introduciamo il Volume di scambio come regressore esterno.
model_sarimax = SARIMAX(endog=train_target, 
                        exog=train_exog, 
                        order=(1, 0, 1), 
                        seasonal_order=(1, 0, 1, 7),
                        enforce_stationarity=False, 
                        enforce_invertibility=False)

fitted_sarimax = model_sarimax.fit(disp=False)

# Stampa delle metriche informative
print(f"AIC: {fitted_sarimax.aic:.2f}")
print(f"BIC: {fitted_sarimax.bic:.2f}")


print("\n--- 3. FORECASTING E VALUTAZIONE SUL TEST SET ---")
# Generazione previsioni fornendo al modello la variabile esogena per il periodo di test
forecast_results = fitted_sarimax.get_forecast(steps=len(test_target), exog=test_exog)
predictions = forecast_results.predicted_mean
conf_int = forecast_results.conf_int()

# Calcolo Metriche di Errore
mae = mean_absolute_error(test_target, predictions)
rmse = np.sqrt(mean_squared_error(test_target, predictions))
r2 = r2_score(test_target, predictions)

print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared (R2): {r2:.4f}")


# --- 4. VISUALIZZAZIONE DELLE PREVISIONI ---
plt.figure(figsize=(14, 7))

# Plottiamo gli ultimi 200 giorni di training per dare contesto
plt.plot(train_target.index[-200:], train_target.iloc[-200:], label='Dati di Training (ultimi 200 gg)', color='gray', alpha=0.6)

# Dati reali di Test
plt.plot(test_target.index, test_target, label='Dati Reali (Test Set)', color='#1f77b4', linewidth=1.5)

# Previsioni SARIMAX
plt.plot(predictions.index, predictions, label='Previsioni SARIMAX', color='#2ca02c', linestyle='-', linewidth=2)

# Intervallo di confidenza
plt.fill_between(conf_int.index, 
                 conf_int.iloc[:, 0], 
                 conf_int.iloc[:, 1], 
                 color='#2ca02c', alpha=0.15, label='Intervallo di confidenza (95%)')

plt.title("Previsioni Modello SARIMAX (con Volume e Stagionalità) vs Dati Reali", fontsize=15, fontweight='bold')
plt.xlabel("Data")
plt.ylabel("Variazione (Close - Open) [USD]")
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()