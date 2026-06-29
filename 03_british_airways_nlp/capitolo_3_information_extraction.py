import pandas as pd
import spacy
import yake
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter

print("--- INIZIO PIPELINE INFORMATION EXTRACTION ---")

# ============================================================
# 0. CARICAMENTO DATI
# ============================================================
df = pd.read_csv('data/BA_AirlineReviews_Cleaned.csv')
df = df.dropna(subset=['CleanedText', 'ReviewBody', 'Recommended'])
print(f"Dataset caricato: {len(df)} recensioni.")

# Suddivisione in positive e negative (useremo ReviewBody per NER, CleanedText per KPE)
df_pos = df[df['Recommended'] == 'yes']
df_neg = df[df['Recommended'] == 'no']

# ============================================================
# SEZIONE 3.3.1 — KEYPHRASE EXTRACTION (KPE) con YAKE!
# ============================================================
print("\n[KPE] Avvio Keyphrase Extraction con YAKE!...")

# YAKE! (Yet Another Keyword Extractor) è un algoritmo non supervisionato
# che estrae le frasi chiave basandosi sulla loro frequenza e connessione
# nel grafo del testo — senza richiedere dati etichettati.
# Il punteggio di YAKE è INVERSO: più basso = più rilevante.

def extract_keyphrases(text_series, top_n=15, max_ngram=3):
    """
    Concatena tutte le recensioni di una serie e applica YAKE!
    per estrarre le top_n keyphrase più rilevanti.
    """
    # Uniamo tutte le recensioni in un unico corpus
    corpus = " ".join(str(t) for t in text_series if pd.notnull(t))

    kw_extractor = yake.KeywordExtractor(
        lan="en",          # lingua inglese
        n=max_ngram,       # considera n-grammi fino a 3 parole
        dedupLim=0.7,      # soglia di deduplicazione (evita frasi simili)
        top=top_n,
        features=None
    )
    keywords = kw_extractor.extract_keywords(corpus)
    # Restituisce lista di tuple (keyphrase, score): score più basso = più importante
    return keywords

# Estrazione su tutto il corpus
kp_all   = extract_keyphrases(df['CleanedText'],     top_n=15)
kp_pos   = extract_keyphrases(df_pos['CleanedText'], top_n=15)
kp_neg   = extract_keyphrases(df_neg['CleanedText'], top_n=15)

print(f"  [OK] Estratte {len(kp_all)} keyphrase dal corpus generale.")
print(f"  [OK] Estratte {len(kp_pos)} keyphrase dalle recensioni positive.")
print(f"  [OK] Estratte {len(kp_neg)} keyphrase dalle recensioni negative.")

# --- GRAFICO 1: Top Keyphrase Positive vs Negative ---
# Invertiamo lo score (1/score) per avere "più alto = più importante" nel grafico
def build_kp_df(kp_list):
    df_kp = pd.DataFrame(kp_list, columns=['Keyphrase', 'Score'])
    df_kp['Importance'] = 1 / df_kp['Score']
    df_kp['Importance'] = df_kp['Importance'] / df_kp['Importance'].max()  # normalizza 0-1
    return df_kp

df_kp_pos = build_kp_df(kp_pos)
df_kp_neg = build_kp_df(kp_neg)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Grafico keyphrase positive
axes[0].barh(df_kp_pos['Keyphrase'][::-1], df_kp_pos['Importance'][::-1],
             color='#2ca02c', edgecolor='black', alpha=0.85)
axes[0].set_title('Top Keyphrase — Recensioni Positive\n(Recommended: Yes)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Rilevanza (normalizzata)', fontsize=11)
axes[0].set_xlim(0, 1.1)
axes[0].grid(axis='x', linestyle='--', alpha=0.5)

# Grafico keyphrase negative
axes[1].barh(df_kp_neg['Keyphrase'][::-1], df_kp_neg['Importance'][::-1],
             color='#d62728', edgecolor='black', alpha=0.85)
axes[1].set_title('Top Keyphrase — Recensioni Negative\n(Recommended: No)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Rilevanza (normalizzata)', fontsize=11)
axes[1].set_xlim(0, 1.1)
axes[1].grid(axis='x', linestyle='--', alpha=0.5)

plt.suptitle('Keyphrase Extraction (YAKE!) — Confronto Positive vs Negative',
             fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('kpe_positive_vs_negative.png', bbox_inches='tight')
plt.close()
print("  [OK] Grafico salvato: 'kpe_positive_vs_negative.png'")

# --- GRAFICO 2: Tabella visiva top-10 confronto ---
top10_pos = [kp for kp, _ in kp_pos[:10]]
top10_neg = [kp for kp, _ in kp_neg[:10]]

fig, ax = plt.subplots(figsize=(12, 5))
ax.axis('off')

table_data = [[str(i+1), top10_pos[i], top10_neg[i]] for i in range(10)]
col_labels = ['#', 'Keyphrase — Positive ✅', 'Keyphrase — Negative ❌']

table = ax.table(cellText=table_data, colLabels=col_labels,
                 loc='center', cellLoc='left')
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.4, 1.8)

# Colorazione header e colonne
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor('#404040')
        cell.set_text_props(color='white', fontweight='bold')
    elif col == 1:
        cell.set_facecolor('#d4edda')
    elif col == 2:
        cell.set_facecolor('#f8d7da')
    else:
        cell.set_facecolor('#f9f9f9')

plt.title('Confronto Top-10 Keyphrase: Positive vs Negative', fontsize=14,
          fontweight='bold', pad=20)
plt.savefig('kpe_table_comparison.png', bbox_inches='tight')
plt.close()
print("  [OK] Tabella salvata: 'kpe_table_comparison.png'")

# --- VALIDAZIONE: correlazione keyphrase con rating numerici ---
# Verifica che le keyphrase negative emergano in recensioni con rating basso
rating_cols = ['SeatComfort', 'CabinStaffService', 'Food&Beverages',
               'GroundService', 'ValueForMoney', 'InflightEntertainment']
# Teniamo solo colonne presenti nel dataset
rating_cols = [c for c in rating_cols if c in df.columns]

if rating_cols:
    avg_pos = df_pos[rating_cols].mean()
    avg_neg = df_neg[rating_cols].mean()

    val_df = pd.DataFrame({'Positive': avg_pos, 'Negative': avg_neg})

    fig, ax = plt.subplots(figsize=(10, 5))
    val_df.plot(kind='bar', ax=ax, color=['#2ca02c', '#d62728'],
                edgecolor='black', alpha=0.85)
    ax.set_title('Validazione KPE: Rating Medi per Aspetto\n(Positive vs Negative)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Aspetto del Servizio')
    ax.set_ylabel('Rating Medio (1-5)')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
    ax.legend(['Positive (Recommended: Yes)', 'Negative (Recommended: No)'])
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('kpe_validation_ratings.png', bbox_inches='tight')
    plt.close()
    print("  [OK] Grafico di validazione salvato: 'kpe_validation_ratings.png'")

print("\n[KPE] Keyphrase Extraction completata!")

# ============================================================
# SEZIONE 3.3.2 — NAMED ENTITY RECOGNITION (NER) con spaCy
# ============================================================
print("\n[NER] Avvio Named Entity Recognition con spaCy...")

# Carichiamo il modello pre-addestrato di spaCy per l'inglese.
# La NER in spaCy è modellata come sequence classification:
# la previsione dell'entità per ogni token dipende dal contesto circostante.
try:
    nlp = spacy.load("en_core_web_sm")
    print("  [OK] Modello spaCy 'en_core_web_sm' caricato.")
except OSError:
    print("  [!] Modello non trovato. Esegui: python -m spacy download en_core_web_sm")
    exit()

# Per efficienza processiamo un campione rappresentativo (max 800 per classe)
# usando pipe() di spaCy che è ottimizzato per batch
SAMPLE_SIZE = 800
sample_pos = df_pos['ReviewBody'].dropna().sample(
    min(SAMPLE_SIZE, len(df_pos)), random_state=42).tolist()
sample_neg = df_neg['ReviewBody'].dropna().sample(
    min(SAMPLE_SIZE, len(df_neg)), random_state=42).tolist()

def extract_entities(texts, entity_types):
    """
    Applica il pipeline NER di spaCy su una lista di testi
    e restituisce un Counter con le entità estratte per tipo.
    """
    entities = {etype: [] for etype in entity_types}
    for doc in nlp.pipe(texts, batch_size=64, disable=["tagger", "parser"]):
        for ent in doc.ents:
            if ent.label_ in entity_types:
                # Normalizziamo: minuscolo, strip spazi
                entities[ent.label_].append(ent.text.strip().lower())
    return {k: Counter(v) for k, v in entities.items()}

# Tipi di entità rilevanti per il dominio aereo (dalle slide: luoghi, org, date/time)
ENTITY_TYPES = ['GPE', 'LOC', 'ORG', 'TIME', 'DATE', 'CARDINAL']

print("  Elaborazione recensioni positive con spaCy NER...")
ents_pos = extract_entities(sample_pos, ENTITY_TYPES)

print("  Elaborazione recensioni negative con spaCy NER...")
ents_neg = extract_entities(sample_neg, ENTITY_TYPES)

print("  [OK] Estrazione entità completata.")

# --- GRAFICO 3: Top Luoghi (GPE) menzionati nelle negative ---
TOP_N = 15

def get_top_entities(counter, top_n):
    return pd.DataFrame(counter.most_common(top_n), columns=['Entità', 'Frequenza'])

df_gpe_neg = get_top_entities(ents_neg['GPE'], TOP_N)
df_gpe_pos = get_top_entities(ents_pos['GPE'], TOP_N)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

axes[0].barh(df_gpe_pos['Entità'][::-1], df_gpe_pos['Frequenza'][::-1],
             color='#2ca02c', edgecolor='black', alpha=0.85)
axes[0].set_title(f'Top {TOP_N} Luoghi (GPE)\nRecensioni Positive', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Frequenza', fontsize=11)
axes[0].grid(axis='x', linestyle='--', alpha=0.5)

axes[1].barh(df_gpe_neg['Entità'][::-1], df_gpe_neg['Frequenza'][::-1],
             color='#d62728', edgecolor='black', alpha=0.85)
axes[1].set_title(f'Top {TOP_N} Luoghi (GPE)\nRecensioni Negative', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Frequenza', fontsize=11)
axes[1].grid(axis='x', linestyle='--', alpha=0.5)

plt.suptitle('NER — Luoghi (GPE) più menzionati: Positive vs Negative',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('ner_gpe_comparison.png', bbox_inches='tight')
plt.close()
print("  [OK] Grafico salvato: 'ner_gpe_comparison.png'")

# --- GRAFICO 4: Entità temporali (TIME) nelle positive vs negative ---
# Le entità TIME includono espressioni come "3 hours", "overnight", "45 minutes"
# La loro maggiore frequenza nelle negative è un indicatore di disservizi e attese

df_time_pos = get_top_entities(ents_pos['TIME'], 12)
df_time_neg = get_top_entities(ents_neg['TIME'], 12)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].barh(df_time_pos['Entità'][::-1], df_time_pos['Frequenza'][::-1],
             color='#1f77b4', edgecolor='black', alpha=0.85)
axes[0].set_title('Entità Temporali (TIME)\nRecensioni Positive', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Frequenza', fontsize=11)
axes[0].grid(axis='x', linestyle='--', alpha=0.5)

axes[1].barh(df_time_neg['Entità'][::-1], df_time_neg['Frequenza'][::-1],
             color='#ff7f0e', edgecolor='black', alpha=0.85)
axes[1].set_title('Entità Temporali (TIME)\nRecensioni Negative', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Frequenza', fontsize=11)
axes[1].grid(axis='x', linestyle='--', alpha=0.5)

plt.suptitle('NER — Espressioni Temporali: Positive vs Negative',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('ner_time_comparison.png', bbox_inches='tight')
plt.close()
print("  [OK] Grafico salvato: 'ner_time_comparison.png'")

# --- GRAFICO 5: Distribuzione dei tipi di entità (Positive vs Negative) ---
# Mostra quante entità di ogni tipo vengono estratte nelle due classi

def total_entities(ents_dict):
    return {k: sum(v.values()) for k, v in ents_dict.items()}

totals_pos = total_entities(ents_pos)
totals_neg = total_entities(ents_neg)

df_totals = pd.DataFrame({
    'Positive': totals_pos,
    'Negative': totals_neg
}).fillna(0)

fig, ax = plt.subplots(figsize=(10, 5))
df_totals.plot(kind='bar', ax=ax, color=['#2ca02c', '#d62728'],
               edgecolor='black', alpha=0.85)
ax.set_title('NER — Distribuzione dei Tipi di Entità Estratte\n(Positive vs Negative)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Tipo di Entità (spaCy)')
ax.set_ylabel('Frequenza Totale')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(['Positive (Recommended: Yes)', 'Negative (Recommended: No)'])
ax.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('ner_entity_distribution.png', bbox_inches='tight')
plt.close()
print("  [OK] Grafico salvato: 'ner_entity_distribution.png'")

# --- REPORT TESTUALE ---
print("\n" + "="*55)
print("--- RIEPILOGO INFORMATION EXTRACTION ---")
print("="*55)

print("\n[KPE] Top 5 keyphrase — Positive:")
for kp, score in kp_pos[:5]:
    print(f"  '{kp}'  (score: {score:.4f})")

print("\n[KPE] Top 5 keyphrase — Negative:")
for kp, score in kp_neg[:5]:
    print(f"  '{kp}'  (score: {score:.4f})")

print("\n[NER] Top 5 luoghi (GPE) — Negative:")
for ent, freq in ents_neg['GPE'].most_common(5):
    print(f"  '{ent}'  (freq: {freq})")

print("\n[NER] Top 5 entità temporali (TIME) — Negative:")
for ent, freq in ents_neg['TIME'].most_common(5):
    print(f"  '{ent}'  (freq: {freq})")

print("\n--- Pipeline Information Extraction completata! ---")
print("File generati:")
print("  - kpe_positive_vs_negative.png")
print("  - kpe_table_comparison.png")
print("  - kpe_validation_ratings.png")
print("  - ner_gpe_comparison.png")
print("  - ner_time_comparison.png")
print("  - ner_entity_distribution.png")