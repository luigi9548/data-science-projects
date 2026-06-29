import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Scarica il dizionario di VADER (necessario solo la prima volta)
nltk.download('vader_lexicon', quiet=True)

print("Caricamento del dataset in corso...")
# 1. Carica il dataset su cui abbiamo lavorato (assicurati che sia nella stessa cartella)
df = pd.read_csv('data/BA_AirlineReviews_Cleaned.csv')

# Assicuriamoci che non ci siano valori vuoti nel testo originale
df = df.dropna(subset=['ReviewBody', 'Recommended'])

# 2. Inizializza l'analizzatore VADER
sia = SentimentIntensityAnalyzer()

# 3. Funzione per classificare il sentiment con le soglie standard di VADER
def classify_vader(text):
    # Calcola il compound score sul testo
    score = sia.polarity_scores(str(text))['compound']
    
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

print("Applicazione di VADER su tutte le recensioni. Potrebbe volerci qualche secondo...")

# Applichiamo VADER al testo ORIGINALE (ReviewBody) per sfruttare punteggiatura e maiuscole
df['Vader_Sentiment'] = df['ReviewBody'].apply(classify_vader)

# Salviamo anche il punteggio numerico puro, può sempre servire
df['Vader_Score'] = df['ReviewBody'].apply(lambda x: sia.polarity_scores(str(x))['compound'])

# 4. Prepariamo la "Verità" (Ground Truth) usando la colonna Recommended
# 'yes' diventa 'Positive', 'no' diventa 'Negative'
df['True_Sentiment'] = df['Recommended'].map({'yes': 'Positive', 'no': 'Negative'})

# 5. Calcoliamo i risultati
accuracy = accuracy_score(df['True_Sentiment'], df['Vader_Sentiment'])

print("\n" + "="*50)
print("--- RISULTATI VADER SENTIMENT ANALYSIS ---")
print("="*50)
print(f"Accuratezza (Accuracy) complessiva: {accuracy:.2%}\n")

print("Dettaglio del Report di Classificazione:")
# Nota: il classification report mostrerà anche i 'Neutral' predetti da VADER 
# (che abbassano l'accuracy perché la realtà è solo Pos/Neg)
print(classification_report(df['True_Sentiment'], df['Vader_Sentiment'], zero_division=0))

# ==========================================
# 6. GENERAZIONE IMMAGINI VADER
# ==========================================
print("\nGenerazione delle immagini grafiche in corso...")

# --- Grafico 1: Matrice di Confusione ---
# Rimuoviamo eventuali 'Neutral' predetti per la matrice per confrontare solo Pos/Neg
df_filtered = df[df['Vader_Sentiment'].isin(['Positive', 'Negative'])]
cm = confusion_matrix(df_filtered['True_Sentiment'], df_filtered['Vader_Sentiment'], labels=['Negative', 'Positive'])

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Negative Predetto', 'Positive Predetto'], 
            yticklabels=['Negative Reale', 'Positive Reale'])
plt.title('Matrice di Confusione - VADER', fontsize=14)
plt.savefig('vader_confusion_matrix.png', bbox_inches='tight')
plt.close()

# --- Grafico 2: Distribuzione Reale vs Predetta ---
true_counts = df['True_Sentiment'].value_counts().rename('Reale (Recommended)')
vader_counts = df['Vader_Sentiment'].value_counts().rename('Predetto (VADER)')

dist_df = pd.concat([true_counts, vader_counts], axis=1).fillna(0)

plt.figure(figsize=(10, 6))
dist_df.plot(kind='bar', color=['#2ca02c', '#1f77b4'], edgecolor='black')
plt.title('Distribuzione del Sentiment: Reale vs VADER', fontsize=14)
plt.ylabel('Numero di Recensioni')
plt.xticks(rotation=0)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('vader_distribution.png', bbox_inches='tight')
plt.close()

print("Immagini salvate: 'vader_confusion_matrix.png' e 'vader_distribution.png'")

# ==========================================
# 7. SALVATAGGIO DEL DATASET AGGIORNATO
# ==========================================
df.to_csv('data/BA_AirlineReviews_Vader.csv', index=False)
print("\nAnalisi completata! Il dataset aggiornato è stato salvato in 'BA_AirlineReviews_Vader.csv'")