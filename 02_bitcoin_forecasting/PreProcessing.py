import pandas as pd
import numpy as np
import os

# pd.read_csv(): Carica i dati da un file di testo (CSV) e li struttura all'interno 
# di un oggetto bidimensionale chiamato DataFrame.
current_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(current_dir, "Bitcoin_Price_Dataset_2014_2023.csv"))


# df.info(): Stampa un riepilogo conciso del DataFrame, inclusi i tipi di dato (dtype) delle colonne, 
# la quantità di memoria occupata e il conteggio dei valori non nulli (non-null).
print("Info dataset:")
df.info()

# df.describe(): Genera statistiche descrittive (conteggio, media, deviazione standard, percentili, min, max) 
# ignorando i valori nulli, calcolate automaticamente su tutte le colonne di tipo numerico.
print("\nStatistiche descrittive:")
print(df.describe())

# df.duplicated(): Valuta le righe del DataFrame e restituisce una Series booleana (True se la riga è duplicata).
# .sum(): Funzione di aggregazione che calcola la somma dei valori booleani (trattando True come 1 e False come 0).
print("\nDuplicati totali presenti:", df.duplicated().sum())

# df.isnull(): Crea un DataFrame booleano della stessa dimensione dell'originale, mappando True sui valori NaN/Null.
# .sum(): Aggrega le colonne restituendo il conteggio totale dei valori True (mancanti) per ciascuna di esse.
print("\nValori mancanti per colonna:")
print(df.isnull().sum())


# pd.to_datetime(): Analizza e converte array o Series di stringhe in oggetti datetime nativi di Pandas (datetime64[ns]),
# abilitando l'accesso alle proprietà e ai metodi di indicizzazione basati sul tempo.
df['Date'] = pd.to_datetime(df['Date'])

# df.set_index(): Sostituisce l'indice numerico predefinito del DataFrame con i valori della colonna specificata.
# Il parametro inplace=True applica la mutazione direttamente all'oggetto in memoria senza restituirne una nuova copia.
df.set_index('Date', inplace=True)

# df.sort_index(): Esegue un ordinamento del DataFrame basandosi sui valori dell'indice. 
# Quando l'indice è di tipo datetime, l'ordinamento avviene in stretta sequenza cronologica.
df.sort_index(inplace=True)

# df.ffill(): Esegue un'imputazione di tipo "Forward Fill". Scandisce la serie e, in presenza di un valore NaN, 
# lo sostituisce propagando in avanti l'ultimo valore non nullo osservato precedentemente.
# una sorta di ZOH
df = df.ffill()

# df.index.duplicated(): Restituisce un array booleano identificando valori dell'indice ripetuti (keep='first' mappa la prima occorrenza come False).
# L'operatore bitwise '~' (NOT) inverte la logica dell'array, passando l'output come filtro (masking) per mantenere solo righe con indici univoci.
df = df[~df.index.duplicated(keep='first')]


# Operazione vettoriale (broadcasting): esegue la sottrazione elemento per elemento tra due Series 
# allineandole in base all'indice, e alloca il risultato in una nuova colonna del DataFrame.
df['Diff'] = df['Close'] - df['Open']


# Indicizzazione booleana sull'indice: il filtro valuta gli oggetti datetime dell'indice confrontandoli con una stringa 
# (convertita implicitamente sotto il cofano). 
# .copy(): Alloca un nuovo oggetto in memoria disconnesso dal DataFrame di origine, per evitare il "SettingWithCopyWarning".
# se dovessi avere problemi con Arima riduci il numero di righe
# df_recent = df[df.index >= '2019-01-01'].copy()
df_ready = df.copy()

print("\nDataset finale pronto per l'analisi (prime 5 righe):")
print(df_ready[['Open', 'Close', 'Volume', 'Diff']].head())

# df.to_csv(): Serializza e scrive il DataFrame in un file di testo su disco in formato CSV.
df_ready.to_csv("bitcoin_time_series_preprocessed.csv")