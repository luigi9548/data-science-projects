import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# 1. CARICAMENTO DATI
# Assicurati che lo script sia nella stessa cartella del file CSV generato prima
current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, "dataset_ready_for_ml.csv")

df = pd.read_csv(csv_path)

X = df.drop('Is_Profitable', axis=1)
y = df['Is_Profitable']

# 2. SPLIT TRAIN/TEST 
# Usiamo il 20% per il test e random_state=42 per replicabilità
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. ADDESTRAMENTO MODELLO
# max_depth=5 serve per non rendere l'albero troppo "ramificato" e illeggibile
model_tree = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
model_tree.fit(X_train, y_train)

# 4. PREDIZIONE E VALUTAZIONE
y_pred = model_tree.predict(X_test)

print("-" * 30)
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nReport di Classificazione:")
print(classification_report(y_test, y_pred))
print("-" * 30)

# 5. GENERAZIONE MATRICE DI CONFUSIONE (Figura 26)
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens') # Colore verde per distinguerla dalla Logistic
plt.title('Matrice di Confusione: Decision Tree')
plt.xlabel('Predetto')
plt.ylabel('Reale')
plt.savefig(os.path.join(current_dir, 'matrice_tree.png'))
plt.show()

# 6. VISUALIZZAZIONE ESTRUTTURA ALBERO (Figura 27)
# Questo comando disegna l'albero con le domande (es. Load_Factor <= 0.5)
plt.figure(figsize=(20, 10))
plot_tree(model_tree, 
            feature_names=X.columns, 
            class_names=['Perdita', 'Profitto'], 
            filled=True, 
            rounded=True, 
            fontsize=10)
plt.title("Struttura Decisionale dell'Albero (Max Depth 5)")
plt.savefig(os.path.join(current_dir, 'visual_tree.png'))
plt.show()
