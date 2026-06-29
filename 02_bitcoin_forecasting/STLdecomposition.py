import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import STL

# Configurazione dello stile grafico per uniformità visiva nel progetto
sns.set_theme(style='whitegrid')

# Caricamento del dataset pre-processato con ripristino dell'indice temporale
df = pd.read_csv("bitcoin_time_series_preprocessed.csv", parse_dates=['Date'], index_col='Date')


# --- 1. ANALISI ESPLORATIVA STORICA (EDA) ---
# Visualizzazione dell'andamento storico del prezzo di chiusura e della variabile target (Diff)
# per evidenziare eventuali cambi di regime o eteroschedasticità.

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# Plot Prezzo di Chiusura
ax1.plot(df.index, df['Close'], color='#1f77b4', linewidth=1.2)
ax1.set_title("Andamento Storico - Prezzo di Chiusura (Close) Bitcoin", fontsize=14, fontweight='bold')
ax1.set_ylabel("Prezzo (USD)")

# Plot Variabile Target (Close - Open)
ax2.plot(df.index, df['Diff'], color='#d62728', linewidth=0.8, alpha=0.8)
ax2.set_title("Andamento Storico - Variazione Giornaliera (Close - Open)", fontsize=14, fontweight='bold')
ax2.set_ylabel("Differenza (USD)")
ax2.set_xlabel("Data")

plt.tight_layout()
plt.show()


# --- 2. DECOMPOSIZIONE STL (Seasonal-Trend decomposition using LOESS) ---
# Estrazione delle componenti strutturali della serie temporale target (Diff).

print("Esecuzione della Decomposizione STL in corso...")

# Parametrizzazione dell'algoritmo STL:
# - period=7: Il mercato delle criptovalute opera in regime 24/7. La stagionalità 
#   ipotizzata è settimanale.
# - robust=True: Implementazione della riponderazione per minimizzare l'impatto 
#   degli outlier, caratteristica tipica della volatilità del mercato crypto.
stl = STL(df['Diff'], period=7, robust=True)
risultato_stl = stl.fit()

# Generazione dei plot delle componenti (Observed, Trend, Seasonal, Residual)
fig_stl = risultato_stl.plot()
fig_stl.set_size_inches(12, 9)
fig_stl.suptitle("Decomposizione STL della Variazione Giornaliera (Diff)", fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()
plt.show()

# Calcolo metriche di dispersione per la relazione
std_originale = df['Diff'].std()
std_residui = risultato_stl.resid.std()

print(f"\nAnalisi delle componenti di varianza:")
print(f"- Deviazione Standard (Serie Originale): {std_originale:.2f}")
print(f"- Deviazione Standard (Residui): {std_residui:.2f}")
print(f"- Rapporto Rumore/Segnale (Noise-to-Signal ratio): {(std_residui/std_originale)*100:.2f}%")