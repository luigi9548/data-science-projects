import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import os

# 1. Caricamento del dataset pronto
current_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(current_dir, "dataset_ready_for_ml.csv"))

# 2. Divisione in X (input) e y (target)
X = df.drop('Is_Profitable', axis=1)
y = df['Is_Profitable']

# Split 80% training e 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Creazione e addestramento del modello
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 4. Predizioni
y_pred = model.predict(X_test)

# 5. Visualizzazione Risultati: Matrice di Confusione
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Matrice di Confusione: Logistic Regression')
plt.xlabel('Predetto')
plt.ylabel('Reale')
plt.savefig('matrice_confusione_lr.png')
plt.show()

# 6. Stampe per la tesina
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nReport di Classificazione:\n", classification_report(y_test, y_pred))