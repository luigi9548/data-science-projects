import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import re
import dateutil.parser
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# 1. SCARICA I PACCHETTI NLTK (necessari per lemmatizzazione e stopwords)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# 2. CARICAMENTO DEL DATASET
df = pd.read_csv('data/BA_AirlineReviews.csv')

# Impostazione stile grafico
sns.set_theme(style="whitegrid")

# ==========================================
# 3. FASE DI PRE-PROCESSING DEL TESTO
# ==========================================
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
custom_stop = ['ba', 'flight', 'british', 'airways', 'airline', 'fly']
stop_words.update(custom_stop)

def full_clean_text(text):
    if not isinstance(text, str):
        return ''
    # Rimuovi tag
    text = re.sub(r'Not Verified |✅ Trip Verified | Trip Verified ', '', text)
    # Rimuovi URL
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # Rimuovi punteggiatura e numeri (sostituisci con spazio)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    # Minuscolo
    text = text.lower().strip()
    # Tokenizzazione, Stopwords e Lemmatizzazione
    words = text.split()
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(cleaned_words)

# Applica la pulizia e crea la colonna testuale definitiva
df['CleanedText'] = df['ReviewBody'].apply(full_clean_text)

df.to_csv('data/BA_AirlineReviews_Cleaned.csv', index=False)

# ==========================================
# 4. GENERAZIONE DELLE IMMAGINI
# ==========================================

# --- GRAFICO 1: Distribuzione OverallRating ---
plt.figure(figsize=(8,5))
sns.countplot(x='OverallRating', data=df, palette='viridis')
plt.title('Distribuzione del Voto Complessivo (Overall Rating)')
plt.xlabel('Voto (1-10)')
plt.ylabel('Conteggio delle recensioni')
plt.savefig('rating_dist.png', bbox_inches='tight')
plt.close()

# --- GRAFICO 2: Distribuzione Recommended ---
plt.figure(figsize=(6,4))
sns.countplot(x='Recommended', data=df, palette='Set2')
plt.title('Distribuzione delle Raccomandazioni')
plt.xlabel('Raccomandato (yes/no)')
plt.ylabel('Conteggio delle recensioni')
plt.savefig('recommended_dist.png', bbox_inches='tight')
plt.close()

# --- GRAFICO 3: Distribuzione SeatType ---
plt.figure(figsize=(8,5))
sns.countplot(y='SeatType', data=df, order=df['SeatType'].value_counts().index, palette='magma')
plt.title('Distribuzione per Classe di Volo')
plt.xlabel('Conteggio')
plt.ylabel('Classe di Volo')
plt.savefig('seattype_dist.png', bbox_inches='tight')
plt.close()

# --- GRAFICO 4: Analisi Temporale ---
df['ParsedDate'] = df['Datetime'].apply(lambda x: dateutil.parser.parse(x))
df['YearMonth'] = df['ParsedDate'].dt.to_period('M')
trend_data = df.groupby('YearMonth').size()

plt.figure(figsize=(10,5))
trend_data.plot(kind='line', marker='o', color='b')
plt.title('Trend Temporale delle Recensioni')
plt.xlabel('Data (Anno-Mese)')
plt.ylabel('Numero di Recensioni')
plt.grid(True)
plt.savefig('temporal_trend.png', bbox_inches='tight')
plt.close()

# --- GRAFICO 5: Top 10 Rotte ---
top_routes = df['Route'].value_counts().head(10)
plt.figure(figsize=(10,6))
sns.barplot(x=top_routes.values, y=top_routes.index, palette='crest')
plt.title('Top 10 Rotte per Volume di Recensioni')
plt.xlabel('Numero di Recensioni')
plt.ylabel('Rotta')
plt.tight_layout()
plt.savefig('top_routes.png', bbox_inches='tight')
plt.close()

print("Elaborazione completata! Tutti i grafici sono stati salvati.")