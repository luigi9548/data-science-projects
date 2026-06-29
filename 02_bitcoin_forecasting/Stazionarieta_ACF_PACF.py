import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Configurazione stile grafico
sns.set_theme(style='whitegrid')

# Caricamento dataset e indicizzazione
df = pd.read_csv("bitcoin_time_series_preprocessed.csv", parse_dates=['Date'], index_col='Date')

# Isolamento della variabile dipendente (Target)
# Viene rimossa preventivamente qualsiasi eventuale riga NaN residuale per garantire la convergenza degli algoritmi
target_series = df['Diff'].dropna()

print("--- 1. TEST DI STAZIONARIETÀ: AUGMENTED DICKEY-FULLER (ADF) ---")

# L'ipotesi nulla (H0) del test ADF presuppone la presenza di una radice unitaria (serie non stazionaria).
# L'ipotesi alternativa (H1) indica l'assenza di radice unitaria (serie stazionaria).
# Un p-value < 0.05 consente di rigettare H0 con un livello di confidenza del 95%.
adf_result = adfuller(target_series, autolag='AIC')

print(f"Statistica ADF (ADF Statistic): {adf_result[0]:.4f}")
print(f"P-value: {adf_result[1]:.4e}")
print(f"Ritardi utilizzati (Lags used): {adf_result[2]}")
print(f"Numero di osservazioni (Number of Observations): {adf_result[3]}")
print("Valori Critici (Critical Values):")
for key, value in adf_result[4].items():
    print(f"   {key}: {value:.4f}")

# Valutazione formale del p-value
if adf_result[1] < 0.05:
    print("\n-> CONCLUSIONE: Il p-value è < 0.05. Si rigetta l'ipotesi nulla (H0). La serie è STAZIONARIA.")
else:
    print("\n-> CONCLUSIONE: Il p-value è >= 0.05. Non è possibile rigettare l'ipotesi nulla. La serie NON È STAZIONARIA.")


print("\n--- 2. GENERAZIONE CORRELOGRAMMI: ACF e PACF ---")

# Inizializzazione della Figure con 2 subplots verticali
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Funzione di Autocorrelazione (ACF)
# Utilizzata per stimare l'ordine 'q' della componente a Media Mobile (MA).
# L'asse x rappresenta il numero di ritardi (lags), l'area ombreggiata l'intervallo di confidenza al 95%.
plot_acf(target_series, ax=ax1, lags=40, title="Funzione di Autocorrelazione (ACF) - Variabile 'Diff'")
ax1.set_xlabel("Lag (Giorni)")
ax1.set_ylabel("Autocorrelazione")

# Funzione di Autocorrelazione Parziale (PACF)
# Utilizzata per stimare l'ordine 'p' della componente Autoregressiva (AR).
# Il metodo 'ywm' (Yule-Walker Modified) è lo standard per il calcolo della PACF.
plot_pacf(target_series, ax=ax2, lags=40, method='ywm', title="Funzione di Autocorrelazione Parziale (PACF) - Variabile 'Diff'")
ax2.set_xlabel("Lag (Giorni)")
ax2.set_ylabel("Autocorrelazione Parziale")

plt.tight_layout()
plt.show()