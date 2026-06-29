# Airline Route Profitability Analysis — Classification & Clustering

Progetto universitario per il corso di **Data Science** — Università Politecnica delle Marche,
Corso di Laurea Magistrale in Ingegneria Informatica e dell'Automazione (A.A. 2025-2026).

Analisi della redditività delle rotte aeree tramite tecniche di machine learning supervisionate e non supervisionate, applicata a un dataset di circa 7.500 voli operati da Dubai (DXB) su 30 destinazioni internazionali.

---

## Obiettivi

- **Analisi esplorativa** della struttura di ricavi, costi e redditività per rotta, stagione e tipo di aeromobile
- **Classificazione** della redditività dei voli (binaria e multi-classe) tramite Logistic Regression e Decision Tree
- **Clustering** per identificare segmenti operativi omogenei tramite K-Means, DBSCAN e HDBSCAN

---

## Dataset

Fonte: [Kaggle — Airline Route Profitability and Cost Analysis](https://www.kaggle.com/datasets/waleedfaheem/airline-route-profitability-and-cost-analysis)

~7.500 record, 31 colonne. Ogni record rappresenta un singolo volo con informazioni operative (durata, load factor, tipo aeromobile), componenti di ricavo e costo, e indicatori di redditività (profit, profit margin).

---

## Struttura del progetto

```
01_airline_route_profitability/
│
├── airline_route_profitability.csv   # Dataset originale
├── requirements.txt
│
├── Analisi Descrittiva/
│   ├── PreProcessing.py              # Pulizia e imputazione valori mancanti
│   ├── ProfitAnalysis.py             # Distribuzione profitti e profit margin
│   ├── CostAndRevenueAnalysis.py     # Struttura ricavi e costi per volo
│   ├── RouteAnalysis.py              # Redditività per rotta (top/bottom 10)
│   ├── SeasonAnalysis.py             # Impatto stagionalità su load factor e revenue
│   ├── DemandLevelAnalysis.py        # Analisi per livello di domanda
│   ├── LoadFactorAnalysis.py         # Distribuzione load factor
│   ├── AircraftAnalysis.py           # Analisi per tipo di aeromobile
│   ├── TopRotteAnalysis.py           # Top e bottom rotte per profitto medio
│   └── MatriciCorrelazione.py        # Correlazioni Pearson e Spearman
│
├── Classificazione/
│   ├── 1_Classification_Target_Distribution.py   # Analisi distribuzione target
│   ├── 2_Classification_Preprocessing.py         # Encoding, SMOTE, scaling
│   ├── 3_Logistic_Regression_Model.py            # Modello baseline (accuracy ~80%)
│   ├── 4_Classification_DecisionTree.py          # Decision Tree (accuracy ~77%)
│   └── 5_Classification_Multiclass_and_Importance.py  # Multi-classe e feature importance
│
└── Clustering/
    ├── PreClustering.py   # Feature engineering, standardizzazione, PCA
    ├── KMeans.py          # K-Means con elbow method e silhouette score
    ├── DBSCAN.py          # DBSCAN con k-distance plot e grid search
    └── HDBSCAN.py         # HDBSCAN con grid search e confronto con DBSCAN
```

---

## Risultati principali

| Modello | Task | Accuracy |
|---|---|---|
| Logistic Regression | Classificazione binaria (Is_Profitable) | 79.9% |
| Decision Tree | Classificazione binaria (Is_Profitable) | 77.2% |
| Random Forest | Classificazione multi-classe (Profit_Level) | 64.0% |

**Feature importance (Random Forest):** Load Factor (56.1%) · Flight Hours (19.9%) · Route Category Short Haul (7.7%)

**Clustering (K-Means, k=4):**
- Cluster 0 — Long Haul maturo: profit margin medio 5%, profitto assoluto €60k
- Cluster 1 — Short Haul leggero: rotte del Golfo, sostanzialmente in pareggio
- Cluster 2 — Rotte in perdita strutturale: profit margin medio -30%, stagione Low
- Cluster 3 — High Yield: profit margin medio 34%, profitto assoluto €186k

**PCA:** 3 componenti spiegano il 90.5% della varianza totale.

---

## Come eseguire

```bash
pip install -r requirements.txt
```

Eseguire gli script nell'ordine seguente:

1. `Analisi Descrittiva/PreProcessing.py` — genera `airplane_dataset_imputato.csv`
2. Script in `Analisi Descrittiva/` in qualsiasi ordine
3. `Classificazione/2_Classification_Preprocessing.py` — genera `dataset_ready_for_ml.csv`
4. Script in `Classificazione/` in ordine numerico
5. `Clustering/PreClustering.py` — poi `KMeans.py`, `DBSCAN.py`, `HDBSCAN.py`

---

## Tecnologie

Python · pandas · numpy · scikit-learn · imbalanced-learn · scipy · matplotlib · seaborn · hdbscan
