import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configurazione stile
sns.set_theme(style='whitegrid')

# 1. CARICAMENTO E DOWNSAMPLING (Aggregazione Mensile)
df = pd.read_csv("bitcoin_time_series_preprocessed.csv", parse_dates=['Date'], index_col='Date')

# Il metodo resample('ME') aggrega i dati a fine mese calcolando la media, 
# esattamente come descritto nel progetto S&P 500.
df_monthly = df.resample('ME').mean(numeric_only=True)
target_monthly = df_monthly['Diff'].dropna()

print("--- 1. ANALISI ESPLORATIVA DATI MENSILI ---")
plt.figure(figsize=(12, 5))
plt.plot(target_monthly.index, target_monthly, color='#8c564b', marker='o', markersize=4, linewidth=1.5)
plt.title("Andamento Mensile - Variazione Giornaliera Media (Close - Open)", fontsize=14, fontweight='bold')
plt.ylabel("Differenza Media (USD)")
plt.xlabel("Data")
plt.tight_layout()
plt.show()

# Decomposizione STL su dati mensili (period=12 mesi)
stl = STL(target_monthly, period=12, robust=True)
res_stl = stl.fit()
fig_stl = res_stl.plot()
fig_stl.set_figwidth(12)
fig_stl.set_figheight(9)
plt.suptitle("Decomposizione STL - Dati Aggregati per Mese", fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()


print("\n--- 2. TEST DI STAZIONARIETÀ SUI DATI MENSILI ---")
adf_res = adfuller(target_monthly, autolag='AIC')
print(f"Statistica ADF: {adf_res[0]:.4f}")
print(f"P-value: {adf_res[1]:.4e}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
plot_acf(target_monthly, ax=ax1, lags=24, title="Funzione di Autocorrelazione (ACF) - Dati Mensili")
plot_pacf(target_monthly, ax=ax2, lags=24, method='ywm', title="Autocorrelazione Parziale (PACF) - Dati Mensili")
plt.tight_layout()
plt.show()


print("\n--- 3. MODELLAZIONE ARIMA SUI DATI MENSILI ---")
test_size = int(len(target_monthly) * 0.15)
train_m = target_monthly.iloc[:-test_size]
test_m = target_monthly.iloc[-test_size:]

model_m = ARIMA(train_m, order=(1, 0, 1))
fit_m = model_m.fit()

print(f"AIC: {fit_m.aic:.2f}")
print(f"BIC: {fit_m.bic:.2f}")

pred_m = fit_m.get_forecast(steps=len(test_m)).predicted_mean
mae_m = mean_absolute_error(test_m, pred_m)
rmse_m = np.sqrt(mean_squared_error(test_m, pred_m))
r2_m = r2_score(test_m, pred_m)

print(f"MAE Mensile: {mae_m:.2f}")
print(f"RMSE Mensile: {rmse_m:.2f}")
print(f"R2 Mensile: {r2_m:.4f}")

plt.figure(figsize=(14, 6))
plt.plot(train_m.index, train_m, label='Training Mensile', color='gray', alpha=0.6)
plt.plot(test_m.index, test_m, label='Test Mensile (Reale)', color='#1f77b4', linewidth=2)
plt.plot(pred_m.index, pred_m, label='Previsioni ARIMA(1,0,1) Mensile', color='#d62728', linestyle='--', linewidth=2)
plt.title("Previsioni ARIMA Mensile vs Dati Reali", fontsize=15, fontweight='bold')
plt.ylabel("Variazione Media Mensile (USD)")
plt.legend()
plt.tight_layout()
plt.show()