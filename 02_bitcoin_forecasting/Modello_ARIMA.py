import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

# Configurazione stile grafico
sns.set_theme(style='whitegrid')

# 1. CARICAMENTO DATI
df = pd.read_csv("bitcoin_time_series_preprocessed.csv", parse_dates=['Date'], index_col='Date')
target_series = df['Diff'].dropna()

print("--- 1. PREPARAZIONE DEL DATASET ---")
# Train/Test Split Cronologico (NO SHUFFLE per evitare il lookahead bias)
# Riserviamo circa l'ultimo anno (o il 15% dei dati) come Test Set.
test_size = int(len(target_series) * 0.15)
train_series = target_series.iloc[:-test_size]
test_series = target_series.iloc[-test_size:]

print(f"Dimensione Training Set: {len(train_series)} campioni (Fino al {train_series.index[-1].date()})")
print(f"Dimensione Test Set: {len(test_series)} campioni (Dal {test_series.index[0].date()})")


print("\n--- 2. ADDESTRAMENTO MODELLO ARIMA(1, 0, 1) ---")
# Inizializzazione del modello ARIMA. 
# Si usa d=0 in quanto il test ADF ha confermato la stazionarietà della serie.
# Si usa p=1 e q=1 come baseline esplorativa in base all'assenza di forti pattern nell'ACF/PACF.
model = ARIMA(train_series, order=(1, 0, 1))
fitted_model = model.fit()

# Stampa del sommario statistico del modello
print(fitted_model.summary())


print("\n--- 3. DIAGNOSTICA DEI RESIDUI E TEST DI LJUNG-BOX ---")
# La diagnostica visiva genera 4 plot fondamentali per valutare la bontà dell'adattamento:
# 1. Andamento dei residui (deve apparire come white noise)
# 2. Istogramma/KDE (deve approssimare una normale N(0,1))
# 3. Normal Q-Q (i punti devono allinearsi sulla bisettrice)
# 4. Correlogramma (non ci devono essere lag significativi)
fig_diag = fitted_model.plot_diagnostics(figsize=(12, 10))
fig_diag.suptitle("Diagnostica dei Residui - Modello ARIMA(1,0,1)", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# Test di Ljung-Box per la validazione matematica dell'assenza di autocorrelazione
# L'ipotesi nulla (H0) assume l'assenza di autocorrelazione seriale.
# Si estraggono i p-value per i lag 10, 20 e 30 come da prassi (e come nel progetto di riferimento).
lb_test = acorr_ljungbox(fitted_model.resid, lags=[10, 20, 30], return_df=True)
print("\nRisultati Test di Ljung-Box sui residui:")
print(lb_test)


print("\n--- 4. FORECASTING E VALUTAZIONE SUL TEST SET ---")
# Generazione delle previsioni (Out-of-sample)
# L'orizzonte predittivo (steps) equivale alla lunghezza del Test Set.
forecast_results = fitted_model.get_forecast(steps=len(test_series))
predictions = forecast_results.predicted_mean
conf_int = forecast_results.conf_int() # Intervalli di confidenza al 95%

# Calcolo Metriche di Errore
mae = mean_absolute_error(test_series, predictions)
mse = mean_squared_error(test_series, predictions)
rmse = np.sqrt(mse)
# Per il MAPE si aggiunge un epsilon per evitare la divisione per zero, frequente nei rendimenti/differenze
epsilon = 1e-10 
mape = np.mean(np.abs((test_series - predictions) / (test_series + epsilon))) * 100
r2 = r2_score(test_series, predictions)

print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Mean Absolute Percentage Error (MAPE): {mape:.4f}%")
print(f"R-squared (R2): {r2:.4f}")

# Visualizzazione delle Previsioni vs Dati Reali
plt.figure(figsize=(14, 7))
plt.plot(train_series.index[-200:], train_series.iloc[-200:], label='Dati di Training (ultimi 200 gg)', color='gray', alpha=0.6)
plt.plot(test_series.index, test_series, label='Dati Reali (Test Set)', color='#1f77b4', linewidth=1.5)
plt.plot(predictions.index, predictions, label='Previsioni ARIMA(1,0,1)', color='#d62728', linestyle='--', linewidth=2)

# Plot del Cono di Previsione (Intervallo di Confidenza)
plt.fill_between(conf_int.index, 
                 conf_int.iloc[:, 0], 
                 conf_int.iloc[:, 1], 
                 color='#d62728', alpha=0.1, label='Intervallo di confidenza (95%)')

plt.title("Previsioni Modello ARIMA(1,0,1) vs Dati Reali sul Test Set", fontsize=15, fontweight='bold')
plt.xlabel("Data")
plt.ylabel("Variazione (Close - Open) [USD]")
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()