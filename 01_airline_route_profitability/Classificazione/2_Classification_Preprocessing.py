import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. CARICAMENTO DATASET
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
csv_path = os.path.join(parent_dir, "airplane_dataset_classification.csv")
df = pd.read_csv(csv_path)

# 2. FEATURE SELECTION (Sistemata con i tuoi nomi reali)
features_da_tenere = [
    'Aircraft_Type', 
    'Aircraft_Capacity', 
    'Load_Factor', 
    'Flight_Hours', 
    'Season', 
    'Route_Category', 
    'Demand_Level',
    'Is_Profitable'  
]
df_ml = df[features_da_tenere]

# 3. ONE-HOT ENCODING
# Trasforma i testi in colonne di 0 e 1 (escludendo la prima per evitare la multicollinearita)
categorical_cols = ['Aircraft_Type', 'Season', 'Route_Category', 'Demand_Level']
df_final = pd.get_dummies(df_ml, columns=categorical_cols, drop_first=True)

# 4. BILANCIAMENTO DELLE CLASSI (SMOTE + Under-sampling)
X = df_final.drop('Is_Profitable', axis=1)
y = df_final['Is_Profitable']

# Definiamo la strategia combinata
over = SMOTE(sampling_strategy=0.6, random_state=42) # Aumenta la minoranza
under = RandomUnderSampler(sampling_strategy=1.0, random_state=42) # Pareggia la maggioranza

steps = [('o', over), ('u', under)]
pipeline = Pipeline(steps=steps)
X_res, y_res = pipeline.fit_resample(X, y)

# 5. FEATURE SCALING
# Creiamo un DataFrame temporaneo per gestire meglio le colonne
X_res_df = pd.DataFrame(X_res, columns=X.columns)

# Selezioniamo solo le colonne numeriche da standardizzare
cols_to_scale = ['Aircraft_Capacity', 'Load_Factor', 'Flight_Hours']

scaler = StandardScaler()
X_res_df[cols_to_scale] = scaler.fit_transform(X_res_df[cols_to_scale])

# --- NUOVO: GRAFICO DI CONFRONTO PER LO SCALING (Per la Figura 24) ---
# Scegliamo una variabile simbolica, ad esempio 'Load_Factor'
variable_da_graficare = 'Load_Factor'

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Grafico PRIMA dello scaling (recuperiamo i dati originali dal dataframe df_final)
sns.histplot(df_final[variable_da_graficare], kde=True, ax=ax[0], color='skyblue')
ax[0].set_title(f'Distribuzione Originale di {variable_da_graficare}')
ax[0].set_xlabel('Valore Originale')

# Grafico DOPO lo scaling (usiamo i dati scalati X_res_df)
sns.histplot(X_res_df[variable_da_graficare], kde=True, ax=ax[1], color='salmon')
ax[1].set_title(f'Distribuzione Scalata di {variable_da_graficare}')
ax[1].set_xlabel('Valore Standardizzato (Media 0, Dev.Std. 1)')

plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'fig24_scaling.png')) # Salva l'immagine per la tesi
plt.show()

# 6. GRAFICO DI CONFRONTO 
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(x=y, ax=ax[0], palette='viridis')
ax[0].set_title('Distribuzione Originale (Sbilanciata)')
sns.countplot(x=y_res, ax=ax[1], palette='magma')
ax[1].set_title('Distribuzione Finale (Bilanciata)')
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'fig23_resampling.png'))
plt.show()

# 7. SALVATAGGIO DATASET FINALE
df_balanced = X_res_df.copy() 
df_balanced['Is_Profitable'] = y_res.values
output_file = os.path.join(current_dir, "dataset_ready_for_ml.csv")
df_balanced.to_csv(output_file, index=False)

print("Preprocessing concluso con successo!")
print(f"File salvato: {output_file}")
print(f"Variabili finali (incluse le dummy): {df_final.columns.tolist()}")