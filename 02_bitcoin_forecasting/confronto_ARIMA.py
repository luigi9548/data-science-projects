import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. CARICAMENTO E PREPARAZIONE DATI
df = pd.read_csv("bitcoin_time_series_preprocessed.csv", parse_dates=['Date'], index_col='Date')
target_series = df['Diff'].dropna()

test_size = int(len(target_series) * 0.15)
train_series = target_series.iloc[:-test_size]
test_series = target_series.iloc[-test_size:]

# 2. ADDESTRAMENTO MODELLO ARIMA(0,0,0) - White Noise
model_000 = ARIMA(train_series, order=(0, 0, 0))
fitted_000 = model_000.fit()
pred_000 = fitted_000.get_forecast(steps=len(test_series)).predicted_mean

# 3. ADDESTRAMENTO MODELLO ARIMA(1,0,1) - Baseline empirica
model_101 = ARIMA(train_series, order=(1, 0, 1))
fitted_101 = model_101.fit()
pred_101 = fitted_101.get_forecast(steps=len(test_series)).predicted_mean

# 4. CALCOLO METRICHE
def calculate_metrics(test, pred):
    mae = mean_absolute_error(test, pred)
    rmse = np.sqrt(mean_squared_error(test, pred))
    r2 = r2_score(test, pred)
    return mae, rmse, r2

mae_000, rmse_000, r2_000 = calculate_metrics(test_series, pred_000)
mae_101, rmse_101, r2_101 = calculate_metrics(test_series, pred_101)

# 5. STAMPA TABELLA DI CONFRONTO
print("-" * 75)
print(f"{'Modello':<15} | {'AIC':<10} | {'BIC':<10} | {'MAE':<10} | {'RMSE':<10} | {'R2':<10}")
print("-" * 75)
print(f"{'ARIMA(0,0,0)':<15} | {fitted_000.aic:<10.2f} | {fitted_000.bic:<10.2f} | {mae_000:<10.2f} | {rmse_000:<10.2f} | {r2_000:<10.4f}")
print(f"{'ARIMA(1,0,1)':<15} | {fitted_101.aic:<10.2f} | {fitted_101.bic:<10.2f} | {mae_101:<10.2f} | {rmse_101:<10.2f} | {r2_101:<10.4f}")
print("-" * 75)