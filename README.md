# Data Science Projects

Raccolta di progetti universitari realizzati per il corso di **Data Science** — Università Politecnica delle Marche, Corso di Laurea Magistrale in Ingegneria Informatica e dell'Automazione (A.A. 2025-2026).

Ogni progetto è autonomo, con il proprio dataset, `requirements.txt` e `README.md` dedicato.

---

## Progetti

### [01 — Airline Route Profitability Analysis](./01_airline_route_profitability/)
Analisi di profittabilità delle rotte aeree tramite tecniche di machine learning supervisionato e non supervisionato. Il progetto include preprocessing con imputazione, classificazione della profittabilità e clustering con DBSCAN e PCA per l'identificazione di segmenti di rotte omogenei.

**Tecnologie:** pandas · scikit-learn · imbalanced-learn · HDBSCAN · matplotlib · seaborn

---

### [02 — Bitcoin Price Forecasting](./02_bitcoin_forecasting/)
Analisi e forecasting della variazione giornaliera del prezzo del Bitcoin (2014–2023) tramite modelli ARIMA/SARIMAX. Il progetto copre decomposizione STL, stationarity testing (ADF), selezione degli ordini tramite ACF/PACF e confronto tra modelli su granularità giornaliera e mensile.

**Tecnologie:** pandas · statsmodels · scikit-learn · matplotlib · seaborn

---

### [03 — NLP su Recensioni British Airways](./03_british_airways_nlp/)
Pipeline completa di Natural Language Processing su 3.701 recensioni di passeggeri. Include sentiment analysis con VADER (74.98% accuracy) e FastText (87.04% accuracy), keyphrase extraction con YAKE! e named entity recognition con spaCy. L'error analysis qualitativa su FastText identifica i pattern sistematici di errore residui.

**Tecnologie:** pandas · nltk · wordcloud · fasttext · spacy · yake · scikit-learn · matplotlib · seaborn

---

### [04 — Social Network Analysis — Star Wars](./04_star_wars_sna/)
Applicazione della SNA all'ecosistema relazionale della saga di Star Wars (Episodi I–VII), modellando 113 personaggi come nodi e interazioni/menzioni come archi pesati. Il progetto analizza Degree, Closeness, Betweenness ed Eigenvector Centrality, strutture (clique, k-core, ego network), community detection con Girvan-Newman e Louvain, e un'analisi dinamica episodio per episodio delle metriche sui personaggi chiave.

**Tecnologie:** NetworkX · matplotlib · seaborn · python-louvain

---

## Struttura del repository

```
data-science-projects/
├── README.md
├── 01_airline_route_profitability/
├── 02_bitcoin_forecasting/
├── 03_british_airways_nlp/
└── 04_star_wars_sna/
```

## Autori

- Luigi Cirullo
- Elena Pagano
- Fabrizio Evangelisti
