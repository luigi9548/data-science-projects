import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
csv_path = os.path.join(parent_dir, "airplane_dataset_imputato.csv")


df = pd.read_csv(csv_path)


# 2. Creazione della variabile Target (Target Engineering)
# 1 se il profitto è positivo, 0 se è negativo o nullo
df['Is_Profitable'] = (df['Profit'] > 0).astype(int)

# 3. Visualizzazione della distribuzione delle classi
plt.figure(figsize=(8, 6))
sns.set_style("whitegrid")
ax = sns.countplot(x='Is_Profitable', data=df, palette='viridis')

# Aggiunta di titoli e label
plt.title('Distribuzione della Variabile Target (Is_Profitable)', fontsize=14, fontweight='bold')
plt.xlabel('Classe (0: Perdita, 1: Profitto)', fontsize=12)
plt.ylabel('Numero di Voli', fontsize=12)

# Aggiunta delle etichette con il conteggio sopra le barre
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='baseline', fontsize=11, color='black', xytext=(0, 5),
                textcoords='offset points')

plt.tight_layout()

# Salvataggio del grafico per la tesina (Figura 21)
plt.savefig('fig21_distribuzione_target.png', dpi=300)
plt.show()

# 4. Salvataggio del dataset aggiornato per i modelli successivi
df.to_csv("airplane_dataset_classification.csv", index=False)

# Stampa delle percentuali per il commento nel testo
print("Distribuzione delle classi:")
print(df['Is_Profitable'].value_counts(normalize=True) * 100)
