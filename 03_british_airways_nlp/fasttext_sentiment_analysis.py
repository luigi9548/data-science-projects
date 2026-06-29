import pandas as pd
import fasttext
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("--- INIZIO PIPELINE FASTTEXT ---")

# 1. Caricamento Dati
print("Caricamento dataset...")
df = pd.read_csv('data/BA_AirlineReviews_Cleaned.csv')
df = df.dropna(subset=['CleanedText', 'Recommended'])

# 2. Preparazione delle Label per FastText
# FastText richiede il formato "__label__NOME_CLASSE testo"
df['FastText_Label'] = df['Recommended'].map({'yes': '__label__Positive', 'no': '__label__Negative'})
df['FastText_Data'] = df['FastText_Label'] + ' ' + df['CleanedText']

# 3. Train/Test Split (80% Train, 20% Test)
# E' fondamentale stratificare per mantenere le proporzioni tra Positive e Negative
train_data, test_data = train_test_split(df, test_size=0.2, stratify=df['Recommended'], random_state=42)

print(f"Dataset diviso: {len(train_data)} recensioni per l'addestramento, {len(test_data)} per il test.")

# 4. Creazione dei file temporanei di testo richiesti da FastText
train_file = 'fasttext_train.txt'
test_file = 'fasttext_test.txt'

train_data['FastText_Data'].to_csv(train_file, index=False, header=False)
test_data['FastText_Data'].to_csv(test_file, index=False, header=False)

# 5. Addestramento del Modello FastText
print("\nAddestramento del modello FastText in corso...")
# wordNgrams=2 significa che guarda anche alle coppie di parole (es. "not good")
model = fasttext.train_supervised(input=train_file, epoch=25, lr=0.1, wordNgrams=2)
print("Addestramento completato!")

# 6. Valutazione sul Test Set
print("\nFase di testing...")
def predict_fasttext(text):
    # Rimuove ritorni a capo per evitare errori di FastText
    text = text.replace('\n', ' ')
    pred = model.predict(text)
    # L'output è una tupla: (('__label__Positive',), array([0.99]))
    return pred[0][0].replace('__label__', '')

# Estraiamo il vero testo e la vera label dal test set per il confronto
test_texts = test_data['CleanedText'].tolist()
true_labels = test_data['Recommended'].map({'yes': 'Positive', 'no': 'Negative'}).tolist()

# Facciamo predire al modello
pred_labels = [predict_fasttext(text) for text in test_texts]

# 7. Metriche e Risultati
accuracy = accuracy_score(true_labels, pred_labels)

print("\n" + "="*50)
print("--- RISULTATI FASTTEXT SENTIMENT ANALYSIS ---")
print("="*50)
print(f"Accuratezza (Accuracy) sul Test Set: {accuracy:.2%}\n")
print("Dettaglio del Report di Classificazione:")
print(classification_report(true_labels, pred_labels))

# ==========================================
# 8. GENERAZIONE IMMAGINI FASTTEXT
# ==========================================
print("\nGenerazione delle immagini grafiche in corso...")

# --- Grafico 1: Matrice di Confusione ---
cm = confusion_matrix(true_labels, pred_labels, labels=['Negative', 'Positive'])

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=['Negative Predetto', 'Positive Predetto'], 
            yticklabels=['Negative Reale', 'Positive Reale'])
plt.title('Matrice di Confusione - FastText (Test Set)', fontsize=14)
plt.savefig('fasttext_confusion_matrix.png', bbox_inches='tight')
plt.close()

# --- Grafico 2: Distribuzione Reale vs Predetta (sul Test Set) ---
true_counts = pd.Series(true_labels).value_counts().rename('Reale (Test Set)')
pred_counts = pd.Series(pred_labels).value_counts().rename('Predetto (FastText)')

dist_df = pd.concat([true_counts, pred_counts], axis=1).fillna(0)

plt.figure(figsize=(10, 6))
dist_df.plot(kind='bar', color=['#2ca02c', '#ff7f0e'], edgecolor='black')
plt.title('Distribuzione del Sentiment nel Test Set: Reale vs FastText', fontsize=14)
plt.ylabel('Numero di Recensioni')
plt.xticks(rotation=0)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('fasttext_distribution.png', bbox_inches='tight')
plt.close()

print("Immagini salvate: 'fasttext_confusion_matrix.png' e 'fasttext_distribution.png'")

# Pulizia dei file temporanei (opzionale ma consigliato)
if os.path.exists(train_file): os.remove(train_file)
if os.path.exists(test_file): os.remove(test_file)

print("\nPipeline FastText completata!")

# --- Error Analysis: Falsi Positivi e Falsi Negativi ---
import textwrap

test_data = test_data.copy()
test_data['True_Label'] = true_labels
test_data['Pred_Label'] = pred_labels

fp = test_data[
    (test_data['True_Label'] == 'Negative') & 
    (test_data['Pred_Label'] == 'Positive')
]['ReviewBody'].head(2).tolist()

fn = test_data[
    (test_data['True_Label'] == 'Positive') & 
    (test_data['Pred_Label'] == 'Negative')
]['ReviewBody'].head(2).tolist()

# def truncate(text, max_chars=500):
#     return text[:max_chars] + "..." if len(text) > max_chars else text

def save_error_image(examples, filename, title, bg_color, header_color):
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('#f5f5f5')
    ax.axis('off')
    ax.set_facecolor('#f5f5f5')

    ax.text(0.5, 0.97, title, transform=ax.transAxes,
            fontsize=13, fontweight='bold', color=header_color,
            verticalalignment='top', horizontalalignment='center')

    y_pos = 0.83
    for i, text in enumerate(examples, 1):
        wrapped = textwrap.fill(text, width=180)
        ax.text(0.01, y_pos, f"Esempio {i}:", transform=ax.transAxes,
                fontsize=10, fontweight='bold', color='#333333',
                verticalalignment='top')
        y_pos -= 0.07
        ax.text(0.01, y_pos, wrapped, transform=ax.transAxes,
                fontsize=9, color='#333333', verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor=bg_color,
                          edgecolor='#cccccc', alpha=0.9),
                wrap=True)
        y_pos -= 0.42

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Immagine salvata: '{filename}'")

save_error_image(
    fp,
    'fasttext_falsi_positivi.png',
    'Falsi Positivi — Recensioni NEGATIVE classificate come POSITIVE',
    '#f8d7da',
    '#d62728'
)

save_error_image(
    fn,
    'fasttext_falsi_negativi.png',
    'Falsi Negativi — Recensioni POSITIVE classificate come NEGATIVE',
    '#d4edda',
    '#2ca02c'
)

