# Social Network Analysis — Star Wars

Progetto universitario per il corso di **Data Science** — Università Politecnica delle Marche,
Corso di Laurea Magistrale in Ingegneria Informatica e dell'Automazione (A.A. 2025-2026).

Applicazione della Social Network Analysis (SNA) all'ecosistema relazionale della saga di Star Wars (Episodi I–VII), modellando 113 personaggi come nodi e le loro interazioni/menzioni come archi pesati per quantificare dinamiche di potere, intermediazione e influenza indiretta.

---

## Obiettivi

- **Costruzione del grafo consolidato**: integrazione di interazioni fisiche (peso x2) e menzioni verbali (peso x1) da sorgenti JSON separate; mappatura degli id numerici ai nomi canonici dei personaggi tra i 7 episodi
- **Analisi delle misure di centralità**: Degree, Closeness, Betweenness ed Eigenvector Centrality, con approcci topologici (non pesati) per Closeness/Betweenness e pesati per Eigenvector
- **Analisi delle strutture**: enumerazione di 3.120 triadi chiuse tramite Bron-Kerbosch, clique massima (13 nodi), 13-core (27 nodi), ego network di R2-D2 (raggio=1)
- **Community detection**: confronto tra Girvan-Newman (top-down, edge betweenness) e Louvain (bottom-up, massimizzazione modularità pesata) su sottografi tematici (fazioni) e temporali (trilogie)
- **Analisi dinamica** (Episodi I–VII): evoluzione episodio per episodio di densità, clustering coefficient medio e metriche di centralità per 5 personaggi chiave (ANAKIN, LUKE, OBI-WAN, EMPEROR, R2-D2)

---

## Dataset

Fonte: [Kaggle — Star Wars Social Network](https://www.kaggle.com/)

Tre tipologie di file JSON estratti dagli script cinematografici:

- `starwars-full-interactions-allCharacters.json` — interazioni fisiche sull'intera saga
- `starwars-full-mentions.json` — menzioni verbali sull'intera saga
- `starwars-episode-[1-7]-interactions.json` — interazioni per singolo episodio (analisi dinamica)

Tutti i file sono inclusi nella cartella `dataset/` e non vengono modificati dagli script.

---

## Struttura del progetto

```
04_star_wars_sna/
│
├── dataset/
│   ├── starwars-full-interactions-allCharacters.json
│   ├── starwars-full-mentions.json
│   ├── starwars-episode-[1-7]-interactions.json
│   └── ... (altri file JSON del dataset)
│
├── requirements.txt
└── Sna2.py                  # Script unico: preprocessing, centralità, strutture, community, analisi dinamica
```

---

## Come eseguire

```bash
pip install -r requirements.txt
python Sna2.py
```

---

## Risultati principali

**Metriche di centralità (grafo globale):**

| Personaggio | Degree | Closeness | Betweenness | Eigenvector |
|---|---|---|---|---|
| R2-D2 | 0.5357 | 0.6747 | 0.1216 | 0.3236 |
| OBI-WAN | 0.5357 | 0.6588 | **0.1318** | 0.2021 |
| ANAKIN | 0.5089 | 0.6474 | 0.1020 | 0.1566 |
| HAN | 0.3661 | 0.6022 | 0.0657 | **0.4331** |
| EMPEROR | 0.4375 | 0.6222 | 0.0775 | — |

R2-D2 e Obi-Wan emergono come i principali "ponti intergenerazionali" della saga. L'Eigenvector Centrality rivela Han Solo come l'eminenza del nucleo qualitativo della Trilogia Originale.

**Community detection (Louvain su epoche storiche):**

- Trilogia Prequel: Obi-Wan, Anakin, Padme, Yoda, Mace Windu, Count Dooku, General Grievous, Emperor, ...
- Trilogia Originale: Han, Luke, Leia, Chewbacca, C-3PO, R2-D2, Lando, Jabba
- Nucleo Imperiale: Darth Vader, Boba Fett, Tarkin
- Trilogia Sequel: Rey, Finn, Poe, Kylo Ren, Snoke, BB-8, Captain Phasma, General Hux

**Analisi dinamica:** la simmetria inversa Anakin→Luke nella Degree Centrality (Ep. III → Ep. IV) quantifica il passaggio generazionale. L'Emperor mostra picchi di Eigenvector Centrality negli Episodi III e VI, confermando il pattern dell'eminenza grigia.

---

## Tecnologie

Python · NetworkX · matplotlib · seaborn · python-louvain
