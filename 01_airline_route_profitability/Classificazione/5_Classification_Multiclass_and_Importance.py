import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# 1. CARICAMENTO DATI
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
csv_path = os.path.join(parent_dir, "airplane_dataset_imputato.csv")


df = pd.read_csv(csv_path)

# 2. DEFINIZIONE TARGET MULTI-CLASSE
def classify_profit(margin):
    if margin < 0:
        return 0 # Loss
    elif margin <= 20:
        return 1 # Low Profit
    else:
        return 2 # High Profit

df['Profit_Level'] = df['Profit_Margin'].apply(classify_profit)

# --- NUOVO PUNTO: 2.1 GRAFICO DISTRIBUZIONE PER FIGURA 22 ---
plt.figure(figsize=(8, 6))
sns.countplot(x='Profit_Level', data=df, palette='viridis')
plt.title('Distribuzione delle Classi di Profitto (Multi-classe)')
plt.xticks(ticks=[0, 1, 2], labels=['Loss (<0%)', 'Low (0-20%)', 'High (>20%)'])
plt.xlabel('Livello di Profitto')
plt.ylabel('Numero di Voli')
plt.savefig(os.path.join(current_dir, 'distribuzione_multi_livello.png'))
plt.show()
# ---------------------------------------------------------

# 3. PREPARAZIONE FEATURE
features = ['Aircraft_Capacity', 'Load_Factor', 'Flight_Hours', 'Aircraft_Type', 'Season', 'Route_Category', 'Demand_Level']
X = df[features]
y = df['Profit_Level']
X = pd.get_dummies(X, drop_first=True)

# Split 80/20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. ADDESTRAMENTO
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. VALUTAZIONE E MATRICE (Per Figura 28 nella 3.7)
y_pred = model.predict(X_test)
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', 
            xticklabels=['Loss', 'Low Profit', 'High Profit'],
            yticklabels=['Loss', 'Low Profit', 'High Profit'])
plt.title('Matrice di Confusione Multi-classe')
plt.xlabel('Predetto')
plt.ylabel('Reale')
plt.savefig(os.path.join(current_dir, 'matrice_multiclasse.png'))
plt.show()

# 6. FEATURE IMPORTANCE (Per Figura 23 nella 3.4.3 / 3.8)
importances = model.feature_importances_
feature_importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)
plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df, palette='magma')
plt.title('Importanza delle Variabili')
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'feature_importance.png'))
plt.show()