# NLP su Recensioni British Airways

Progetto universitario per il corso di **Data Science** — Università Politecnica delle Marche,
Corso di Laurea Magistrale in Ingegneria Informatica e dell'Automazione (A.A. 2025-2026).

Pipeline completa di Natural Language Processing applicata a 3.701 recensioni di passeggeri British Airways, dalla pulizia del testo grezzo fino all'estrazione di conoscenza strutturata.

---

## Obiettivi

- **Pre-processing e analisi descrittiva**: pulizia di `ReviewBody` (rimozione tag, punteggiatura, stop-word, lemmatizzazione), analisi della distribuzione dei rating, classi di volo e trend temporali
- **Analisi lessicale con WordCloud**: esplorazione tematica comparata (positivo vs negativo, Economy vs Business)
- **Sentiment Analysis — approccio lessicale**: classificazione con VADER (accuracy 74.98%), analisi dei falsi positivi/negativi su testo grezzo
- **Sentiment Analysis — approccio supervisionato**: classificazione con FastText su n-grammi di caratteri (accuracy 87.04% sul test set), miglioramento di +12 punti rispetto alla baseline
- **Keyphrase Extraction con YAKE!**: estrazione non supervisionata di trigrammi chiave, confronto polarizzato tra recensioni positive e negative, validazione tramite rating numerici
- **Named Entity Recognition con spaCy**: identificazione di GPE (luoghi), ORG, TIME e DATE su campione di 1.600 recensioni; analisi delle durate di attesa e dei nodi geografici critici

---

## Dataset

Fonte: [Kaggle — British Airways Reviews](https://www.kaggle.com/datasets/chaudharyanshul/airline-reviews/data)

3.701 recensioni di passeggeri con campi testuali (`ReviewBody`, `ReviewHeader`) e rating numerici su comfort, staff, cibo, intrattenimento e value for money. La variabile target è `Recommended` (yes/no).

---

## Struttura del progetto

```
03_british_airways_nlp/
│
├── data/
│   └── BA_AirlineReviews.csv        # Dataset originale (incluso)
│
├── requirements.txt
│
├── capitolo_2.py                    # Pre-processing e analisi descrittiva → genera BA_AirlineReviews_Cleaned.csv
├── capitolo_3.py                    # WordCloud (generale, positivo vs negativo, Economy vs Business)
├── vader_sentiment_analysis.py      # Sentiment Analysis con VADER → genera BA_AirlineReviews_Vader.csv
├── fasttext_sentiment_analysis.py    # Sentiment Analysis con FastText (train/test split, metriche, error analysis)
└── capitolo_3_information_extraction.py  # KPE con YAKE! e NER con spaCy
```

---

## Come eseguire

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Eseguire gli script nell'ordine seguente:

1. `capitolo_2.py` — genera `data/BA_AirlineReviews_Cleaned.csv`
2. `capitolo_3.py` — richiede il CSV pulito
3. `vader_sentiment_analysis.py` — genera `data/BA_AirlineReviews_Vader.csv`
4. `asttext_sentiment_analysis.py` — richiede il CSV pulito
5. `capitolo_3_information_extraction.py` — richiede il CSV pulito

---

## Risultati principali

| Approccio | Accuracy | Note |
|---|---|---|
| VADER (lessicale) | 74.98% | Baseline non supervisionata; sovrastima recensioni positive |
| FastText (supervisionato) | 87.04% | +12 punti rispetto a VADER; gestisce n-grammi e contesto di dominio |

Dall'analisi NER: le recensioni negative citano durate di attesa precise ("3 hours", "2 hours", "24 hours") con densità significativamente superiore rispetto alle positive, confermando il "fattore tempo" come driver principale dell'insoddisfazione.

---

## Sviluppi futuri

- Sostituzione di FastText con **BERT** (modello Transformer) per gestire sarcasmo e strutture argomentative miste
- **Relation Extraction** per collegare entità geografiche (aeroporti) a tipologie di disservizio
- Sistema ibrido NER + **gazetteer** (codici IATA, rotte) per migliorare il riconoscimento in ambito aeronautico

---

## Tecnologie

Python · pandas · numpy · nltk · wordcloud · fasttext · spacy · yake · scikit-learn · matplotlib · seaborn
