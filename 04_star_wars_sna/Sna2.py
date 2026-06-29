"""
Progetto di Social Network Analysis - Star Wars
Il codice esegue:
1. Parsing dei dati (Interazioni + Menzioni)
2. Analisi Esplorativa Statica e Topologica
3. Calcolo delle Metriche di Centralità
4. Individuazione delle Strutture (Triadi, Clique, K-Core, Ego Network)
5. Community Detection (Girvan-Newman vs Louvain)
6. Analisi Dinamica (Evoluzione Episodi I-VII)
"""

import json
import os
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from networkx.algorithms import community
import community.community_louvain as community_louvain #
import warnings

# Disabilitazione dei warning per una visualizzazione pulita dell'output
warnings.filterwarnings('ignore')


# SETUP DIRECTORY DI OUTPUT

output_dir = "grafici_relazione"
output_dir_dyn = "grafici_dinamici"

for directory in[output_dir, output_dir_dyn]:
    if not os.path.exists(directory):
        os.makedirs(directory)


# FUNZIONI DI UTILITÀ PER PLOT E SALVATAGGIO

def salva_distribuzione_centralita(centrality_dict, title, filename):
    plt.figure(figsize=(8, 4))
    sns.histplot(list(centrality_dict.values()), kde=True, color='red', bins=20)
    plt.title(f'Distribuzione - {title}')
    plt.xlabel(title)
    plt.ylabel('Frequenza')
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()

def salva_grafo_centralita(G, centrality_dict, pos, title, filename):
    plt.figure(figsize=(10, 10))
    node_color = [centrality_dict[n] for n in G.nodes()]
    nodes = nx.draw_networkx_nodes(G, pos, node_size=150, node_color=node_color, cmap=plt.cm.viridis, alpha=0.9)
    nx.draw_networkx_edges(G, pos, alpha=0.2)
    nx.draw_networkx_labels(G, pos, font_size=6)
    plt.colorbar(nodes, label=title, shrink=0.7)
    plt.title(f"Visualizzazione Topologica - {title}")
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()

def stampa_top_bottom(centrality_dict, title, n=10):
    sorted_c = sorted(centrality_dict.items(), key=lambda x: x[1], reverse=True)
    print(f"\n--- {title.upper()} ---")
    print(f"Top {n} nodi:")
    for node, val in sorted_c[:n]:
        print(f" - {node}: {val:.4f}")
    print(f"\nBottom {n} nodi:")
    for node, val in sorted_c[-n:]:
        print(f" - {node}: {val:.4f}")

def esegui_test_community(G, subgraph_nodes, test_name, file_prefix):
    nodi_validi = [n for n in subgraph_nodes if G.has_node(n)]
    G_sub = G.subgraph(nodi_validi)
    pos_sub = nx.spring_layout(G_sub, k=0.3, seed=42)
    
    print(f"\n--- COMMUNITY DETECTION: {test_name.upper()} ---")
    print(f"Sottografo analizzato: {G_sub.number_of_nodes()} vertici chiave.")

    # Girvan-Newman
    comp = community.girvan_newman(G_sub)
    gn_comms = next(comp)
    gn_partition = {node: i for i, c in enumerate(gn_comms) for node in c}
    
    print(f"\n[Girvan-Newman] Rilevate {len(gn_comms)} partizioni:")
    for i, c in enumerate(gn_comms):
        print(f" - Comunità GN {i}: {list(c)}")

    plt.figure(figsize=(10, 10))
    cmap_gn = plt.colormaps.get_cmap('Set2')
    colors_gn = [cmap_gn(gn_partition[n] / max(gn_partition.values() if gn_partition.values() else 1)) for n in G_sub.nodes()]
    nx.draw(G_sub, pos_sub, with_labels=True, node_color=colors_gn, node_size=300, font_size=8, edge_color="gray")
    plt.title(f"{test_name} - Metodo Girvan-Newman")
    plt.savefig(os.path.join(output_dir, f"31_{file_prefix}_girvan_newman.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Louvain
    louvain_partition = community_louvain.best_partition(G_sub, weight='weight')
    louvain_comms = {}
    for node, comm_id in louvain_partition.items():
        louvain_comms.setdefault(comm_id,[]).append(node)

    print(f"\n[Louvain] Rilevate {len(louvain_comms)} partizioni:")
    for c_id, members in sorted(louvain_comms.items()):
        print(f" - Comunità Louvain {c_id}: {members}")

    plt.figure(figsize=(10, 10))
    cmap_lv = plt.colormaps.get_cmap('Set2')
    colors_lv = [cmap_lv(louvain_partition[n] / max(louvain_partition.values() if louvain_partition.values() else 1)) for n in G_sub.nodes()]
    nx.draw(G_sub, pos_sub, with_labels=True, node_color=colors_lv, node_size=300, font_size=8, edge_color="gray")
    plt.title(f"{test_name} - Algoritmo Louvain")
    plt.savefig(os.path.join(output_dir, f"32_{file_prefix}_louvain.png"), dpi=300, bbox_inches='tight')
    plt.close()


# Funzione di normalizzazione 
def normalizza_dict(d):
    max_val = max(d.values())
    min_val = min(d.values())
    # Formula Min-Max per portare i valori esattamente tra 0 e 1
    return {k: (v - min_val) / (max_val - min_val) for k, v in d.items()}


#  IMPORTAZIONE DATI E COSTRUZIONE GRAFO STATICO (TUTTA LA SAGA)

print("\n==========================================")
print("   ANALISI STATICA (INTERA SAGA)")
print("==========================================")

interactions_file = 'dataset/starwars-full-interactions-allCharacters.json'
# NOTA: A seconda di come hai rinominato il file delle menzioni, modifica qui il nome:
mentions_file = 'dataset/starwars-full-mentions.json' 

G = nx.Graph()
counter_mentions = 0
counter_links = 0

try:
    # Integrazione delle Interazioni (Legami Forti)
    with open(interactions_file, "r", encoding="utf-8") as f:
        data_int = json.load(f)
        
    idx_to_name_int = {}
    for i, node in enumerate(data_int['nodes']):
        char_name = node['name']
        idx_to_name_int[i] = char_name
        G.add_node(char_name, scenes=node.get('value', 1), color=node.get('colour', '#cccccc'))
        
    for link in data_int['links']:
        source_name = idx_to_name_int[link['source']]
        target_name = idx_to_name_int[link['target']]
        weight = link['value'] * 2  # Peso maggiorato per interazioni dirette
        G.add_edge(source_name, target_name, weight=weight, type='interaction', edge_color='blue')
        counter_links += 1 

    # Integrazione delle Menzioni - Legami Deboli
    # file delle menzioni gestendo il nome alternativo se serve
    if not os.path.exists(mentions_file):
        mentions_file = 'dataset/starwars-full-mentions.json'
        
    with open(mentions_file, "r", encoding="utf-8") as f:
        data_mentions = json.load(f)
        
    idx_to_name_ment = {}
    for i, node in enumerate(data_mentions['nodes']):
        char_name = node['name']
        idx_to_name_ment[i] = char_name
        if not G.has_node(char_name):
            G.add_node(char_name, scenes=node.get('value', 1), color=node.get('colour', '#cccccc'))
            
    for link in data_mentions['links']:
        source_name = idx_to_name_ment[link['source']]
        target_name = idx_to_name_ment[link['target']]
        mention_val = link['value']
        counter_mentions += 1
        
        if G.has_edge(source_name, target_name):
            G[source_name][target_name]['weight'] += mention_val
        else:
            G.add_edge(source_name, target_name, weight=mention_val, type='mention', edge_color='red')

    # Derivazione della distanza sociale per shortest path
    for u, v, d in G.edges(data=True):
        d['distance'] = 1.0 / d['weight'] if d['weight'] > 0 else 1.0

    print("--- IMPORTAZIONE COMPLETATA ---")
    print(f"Nodi totali: {G.number_of_nodes()}")
    print(f"Archi totali: {G.number_of_edges()}")
    print(f"Link interazioni forti: {counter_links}")
    print(f"Link menzioni deboli: {counter_mentions}") 

except FileNotFoundError as e:
    print(f"Errore di caricamento del dataset statico: {e}")
    exit()

# Fissaggio del layout per stabilità visiva comparativa
pos_spring = nx.spring_layout(G, k=0.15, seed=42)


#DESCRIZIONE E ANALISI ESPLORATIVA

print("\n--- METRICHE TOPOLOGICHE GLOBALI ---")
print(f"Densità del grafo: {nx.density(G):.4f}")

largest_cc = max(nx.connected_components(G), key=len)
G_main = G.subgraph(largest_cc)
print(f"Diametro (Componente Connessa Principale): {nx.diameter(G_main)}")
print(f"Raggio (Componente Connessa Principale): {nx.radius(G_main)}")
print(f"Clustering Coefficient Medio: {nx.average_clustering(G):.4f}")

node_colors =[nx.get_node_attributes(G, 'color').get(node, '#cccccc') for node in G.nodes()]
edge_colors = [G[u][v]['edge_color'] for u, v in G.edges()]

# Circular Layout
plt.figure(figsize=(12, 12))
nx.draw(G, nx.circular_layout(G), with_labels=True, node_color=node_colors, 
        edge_color=edge_colors, node_size=150, font_size=6, alpha=0.8)
plt.title("Circular Layout (Blu: Interazioni, Rosso: Menzioni)")
plt.savefig(os.path.join(output_dir, "01_esplorativa_circular.png"), dpi=300, bbox_inches='tight')
plt.close()

# Spring Layout Esplorativo
plt.figure(figsize=(12, 12))
nx.draw(G, pos_spring, with_labels=True, node_color=node_colors, 
        edge_color=edge_colors, node_size=150, font_size=6, alpha=0.8)
plt.title("Spring Layout (Blu: Interazioni, Rosso: Menzioni)")
plt.savefig(os.path.join(output_dir, "02_esplorativa_spring.png"), dpi=300, bbox_inches='tight')
plt.close()

# Distribuzione Pesi e Tipologie
pesi = [d['weight'] for u, v, d in G.edges(data=True)]
tipologie = [d['type'] for u, v, d in G.edges(data=True)]

plt.figure(figsize=(8, 4))
sns.histplot(pesi, kde=True, bins=30, color='purple')
plt.title("Distribuzione delle Intensità Relazionali (Pesi degli Archi)")
plt.xlabel("Peso Combinato")
plt.ylabel("Frequenza")
plt.savefig(os.path.join(output_dir, "03_esplorativa_distribuzione_pesi.png"), dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 4))
sns.countplot(x=tipologie, palette={"interaction": "skyblue", "mention": "salmon"})
plt.title("Ripartizione Tipologica degli Archi")
plt.savefig(os.path.join(output_dir, "04_esplorativa_tipologie_archi.png"), dpi=300, bbox_inches='tight')
plt.close()


# ANALISI DELLE MISURE DI CENTRALITÀ

deg_centrality = nx.degree_centrality(G)
stampa_top_bottom(deg_centrality, "Degree Centrality")
salva_distribuzione_centralita(deg_centrality, "Degree Centrality", "11_distribuzione_degree.png")
salva_grafo_centralita(G, deg_centrality, pos_spring, "Degree Centrality", "12_grafo_degree.png")

# metodo originale con distance
#clo_raw = nx.closeness_centrality(G, distance='distance')
#clo_centrality = normalizza_dict(clo_raw)
clo_centrality = nx.closeness_centrality(G)
stampa_top_bottom(clo_centrality, "Closeness Centrality")
salva_distribuzione_centralita(clo_centrality, "Closeness Centrality", "13_distribuzione_closeness.png")
salva_grafo_centralita(G, clo_centrality, pos_spring, "Closeness Centrality", "14_grafo_closeness.png")

# metodo originale 
# bet_centrality = nx.betweenness_centrality(G, weight='distance')
bet_centrality = nx.betweenness_centrality(G)
stampa_top_bottom(bet_centrality, "Betweenness Centrality")
salva_distribuzione_centralita(bet_centrality, "Betweenness Centrality", "15_distribuzione_betweenness.png")
salva_grafo_centralita(G, bet_centrality, pos_spring, "Betweenness Centrality", "16_grafo_betweenness.png")

eig_centrality = nx.eigenvector_centrality(G, max_iter=1000, weight='weight')
stampa_top_bottom(eig_centrality, "Eigenvector Centrality")
salva_distribuzione_centralita(eig_centrality, "Eigenvector Centrality", "17_distribuzione_eigenvector.png")
salva_grafo_centralita(G, eig_centrality, pos_spring, "Eigenvector Centrality", "18_grafo_eigenvector.png")


# VISUALIZZAZIONE E ANALISI DELLE STRUTTURE

# Estrazione delle Triadi Chiuse
print(f"\n--- TOP 10 TRIADI CHIUSE ---")
#triads =[c for c in nx.find_cliques(G) if len(c) == 3]
triads = set()

for u in G.nodes():
    neighbors = list(G.neighbors(u))
    for i in range(len(neighbors)):
        for j in range(i + 1, len(neighbors)):
            v = neighbors[i]
            w = neighbors[j]
            
            if G.has_edge(v, w):
                triad = tuple(sorted([u, v, w]))
                triads.add(triad)

# Calcolo pesi
triad_weights = []
for triad in triads:
    u, v, w = triad
    weight = (
        G[u][v]['weight'] +
        G[v][w]['weight'] +
        G[u][w]['weight']
    )
    triad_weights.append((triad, weight))

# Ordinamento
triad_weights.sort(key=lambda x: x[1], reverse=True)

print(f"Numero totale di triadi chiuse: {len(triads)}")

# Top 10
for i, (triad, w) in enumerate(triad_weights[:10], 1):
    print(f"Triade {i}: {triad} - Peso totale: {w}")

# Clique Massima
cliques = list(nx.find_cliques(G))
max_clique = max(cliques, key=len)
print(f"\n--- CLIQUE MASSIMA ---")
print(f"Dimensione massimale ({len(max_clique)} nodi): {max_clique}")

G_clique = G.subgraph(max_clique)
plt.figure(figsize=(6, 6))
nx.draw(G_clique, nx.circular_layout(G_clique), with_labels=True, node_color='lightblue', node_size=600, font_size=8)
plt.title("Sottografo Completo Massimale (Clique)")
plt.savefig(os.path.join(output_dir, "21_strutture_clique_massima.png"), dpi=300, bbox_inches='tight')
plt.close()

# K-Core
core_numbers = nx.core_number(G)
max_k = max(core_numbers.values())
main_core = nx.k_core(G, k=max_k)
print(f"\n--- MAIN K-CORE ---")
print(f"Identificato un {max_k}-core strutturato su {main_core.number_of_nodes()} nodi.")

plt.figure(figsize=(8, 8))
nx.draw(main_core, nx.spring_layout(main_core, seed=42), with_labels=True, node_color='lightgreen', node_size=400, font_size=8)
plt.title(f"Sottografo Topologico: Main Core ({max_k}-Core)")
plt.savefig(os.path.join(output_dir, "22_strutture_main_kcore.png"), dpi=300, bbox_inches='tight')
plt.close()

# Ego Network
ego_node = max(deg_centrality, key=deg_centrality.get)
print(f"\n--- EGO NETWORK ---")
print(f"Estrazione dell'orizzonte di osservabilità per il nodo centrale: {ego_node}")
ego_net = nx.ego_graph(G, ego_node, radius=1)

plt.figure(figsize=(8, 8))
nx.draw(ego_net, nx.spring_layout(ego_net, seed=42), with_labels=True, node_color='salmon', node_size=300, font_size=7)
plt.title(f"Ego Network di raggio 1 - Vertice: {ego_node}")
plt.savefig(os.path.join(output_dir, "23_strutture_ego_network.png"), dpi=300, bbox_inches='tight')
plt.close()


# COMMUNITY DETECTION (TEST MULTIPLI)

# TEST A: FAZIONI POLITICO-NARRATIVE
fazioni_target =[
    'LUKE', 'LEIA', 'HAN', 'CHEWBACCA', 'C-3PO', 'R2-D2', 'OBI-WAN', 'YODA', 'QUI-GON', 'PADME', 'MACE WINDU',
    'DARTH VADER', 'EMPEROR', 'COUNT DOOKU', 'DARTH MAUL', 'TARKIN', 'KYLO REN', 'SNOKE', 'GENERAL HUX',
    'JABBA', 'BOBA FETT', 'JANGO FETT', 'GREEDO'
]
esegui_test_community(G, fazioni_target, "Test Fazioni (Jedi vs Sith vs Criminali)", "fazioni")

# TEST B: EPOCHE STORICHE (Trilogie)
epoche_target =[
    # Prequel
    'QUI-GON', 'PADME', 'DARTH MAUL', 'MACE WINDU', 'COUNT DOOKU', 'JANGO FETT', 'GENERAL GRIEVOUS', 'ANAKIN',
    # Original
    'LUKE', 'HAN', 'LEIA', 'DARTH VADER', 'TARKIN', 'JABBA', 'BOBA FETT', 'EMPEROR', 'LANDO',
    # Sequel
    'REY', 'FINN', 'POE', 'KYLO REN', 'BB-8', 'SNOKE', 'GENERAL HUX', 'CAPTAIN PHASMA', 'MAZ',
    # Nodi Trasversali (Boundary Spanners Temporali)
    'OBI-WAN', 'YODA', 'C-3PO', 'R2-D2', 'CHEWBACCA'
]
esegui_test_community(G, epoche_target, "Test Epoche Storiche (Prequel vs Original vs Sequel)", "epoche")



# ANALISI DINAMICA: EVOLUZIONE EPISODI I - VII (TUTTE LE METRICHE)

print("\n==========================================")
print("   ANALISI DINAMICA (EPISODI 1-7)")
print("==========================================")

metrics_over_time = {
    'density': [],
    'avg_clustering':[]
}

# Scegliamo personaggi emblematici per mostrare le diverse sfaccettature del potere
# Anakin (Protagonista Prequel), Luke (Protagonista Original), Obi-Wan (Il Bridge), 
# Emperor (L'Eminenza Grigia), R2-D2 (Il mercante di gossip / Weak Tie)
chars_to_track =['ANAKIN', 'LUKE', 'OBI-WAN', 'EMPEROR', 'R2-D2']

# Struttura dati per salvare le 4 centralità di ogni personaggio nel tempo
char_evolution = {
    'degree': {char: [] for char in chars_to_track},
    'closeness': {char:[] for char in chars_to_track},
    'betweenness': {char:[] for char in chars_to_track},
    'eigenvector': {char:[] for char in chars_to_track}
}

for i in range(1, 8):
    ep_file = f'dataset/starwars-episode-{i}-interactions.json'
    G_ep = nx.Graph()
    
    try:
        with open(ep_file, "r", encoding="utf-8") as f:
            data_ep = json.load(f)
            
        idx_to_name_ep = {idx: n['name'] for idx, n in enumerate(data_ep['nodes'])}
        
        for link in data_ep['links']:
            src, tgt = idx_to_name_ep[link['source']], idx_to_name_ep[link['target']]
            G_ep.add_edge(src, tgt, weight=link['value'])
            
        # Topologia
        metrics_over_time['density'].append(nx.density(G_ep))
        metrics_over_time['avg_clustering'].append(nx.average_clustering(G_ep))
        
        # Pesi e Distanze per gli algoritmi
        for u, v, d in G_ep.edges(data=True):
            d['distance'] = 1.0 / d['weight'] if d['weight'] > 0 else 1.0
            
        # Calcolo delle 4 Metriche per l'intero episodio
        deg_ep = nx.degree_centrality(G_ep)

        
        # usato metodo non pesato
        clo_ep = nx.closeness_centrality(G_ep)
        bet_ep = nx.betweenness_centrality(G_ep)
        try:
            eig_ep = nx.eigenvector_centrality(G_ep, max_iter=1000, weight='weight')
        except nx.PowerIterationFailedConvergence:
            eig_ep = nx.degree_centrality(G_ep) # Fallback in caso di mancata convergenza
        
        # Salvataggio storico per i personaggi tracciati
        for char in chars_to_track:
            char_evolution['degree'][char].append(deg_ep.get(char, 0.0))
            char_evolution['closeness'][char].append(clo_ep.get(char, 0.0))
            char_evolution['betweenness'][char].append(bet_ep.get(char, 0.0))
            char_evolution['eigenvector'][char].append(eig_ep.get(char, 0.0))
            
        print(f"Episodio {i} analizzato con successo.")
        
    except FileNotFoundError:
        print(f"File {ep_file} non trovato. L'analisi dinamica per questo episodio sarà saltata.")

# --- PLOT DINAMICI DELLE 4 METRICHE ---
episodes_labels =['Ep I', 'Ep II', 'Ep III', 'Ep IV', 'Ep V', 'Ep VI', 'Ep VII']
colors =['darkred', 'blue', 'green', 'purple', 'gray'] # Colori per Anakin, Luke, Obi-Wan, Emperor, R2-D2

metric_titles = {
    'degree': 'Degree Centrality (Evoluzione delle Celebrità)',
    'closeness': 'Closeness Centrality (Evoluzione dei "Mercanti di Gossip")',
    'betweenness': 'Betweenness Centrality (Evoluzione dei Bridge/Colli di Bottiglia)',
    'eigenvector': 'Eigenvector Centrality (Evoluzione delle Eminenze Grigie)'
}

# Generazione di 4 grafici separati, uno per ogni metrica
for metric_key, title in metric_titles.items():
    plt.figure(figsize=(12, 6))
    
    for char, color in zip(chars_to_track, colors):
        plt.plot(episodes_labels[:len(char_evolution[metric_key][char])], 
                 char_evolution[metric_key][char], 
                 marker='o', label=char, linewidth=2.5, color=color)

    plt.title(title, fontsize=14)
    plt.ylabel("Valore Metrica")
    plt.xlabel("Episodi")

    # Separatori delle Trilogie
    plt.axvline(x=2.5, color='black', linestyle='--', alpha=0.3)
    plt.axvline(x=5.5, color='black', linestyle='--', alpha=0.3)
    plt.text(1, plt.gca().get_ylim()[1]*0.95, 'Prequel', fontsize=11, alpha=0.6, ha='center')
    plt.text(4, plt.gca().get_ylim()[1]*0.95, 'Originale', fontsize=11, alpha=0.6, ha='center')
    plt.text(6, plt.gca().get_ylim()[1]*0.95, 'Sequel', fontsize=11, alpha=0.6, ha='center')

    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(title="Personaggi")
    plt.savefig(os.path.join(output_dir_dyn, f"52_evoluzione_{metric_key}.png"), dpi=300, bbox_inches='tight')
    plt.close()

print("\nScript Completato! I grafici delle 4 centralità dinamiche sono stati salvati.")

# --- PLOT EVOLUZIONE TOPOLOGICA GLOBALE (DENSITÀ E CLUSTERING) ---
plt.figure(figsize=(12, 6))

# Plot della Densità
plt.plot(episodes_labels[:len(metrics_over_time['density'])], 
         metrics_over_time['density'], 
         marker='o', color='purple', label='Densità (Coesione globale)', linewidth=2.5)

# Plot del Clustering Medio
plt.plot(episodes_labels[:len(metrics_over_time['avg_clustering'])], 
         metrics_over_time['avg_clustering'], 
         marker='s', color='orange', label='Clustering Medio (Triadi Chiuse)', linewidth=2.5)

plt.title("Evoluzione Topologica della Rete (Ep I - VII)", fontsize=14)
plt.ylabel("Valore Metrica")
plt.xlabel("Episodi")

# Separatori delle Trilogie (Prequel, Originale, Sequel)
plt.axvline(x=2.5, color='black', linestyle='--', alpha=0.3)
plt.axvline(x=5.5, color='black', linestyle='--', alpha=0.3)
plt.text(1, plt.gca().get_ylim()[1]*0.95, 'Prequel', fontsize=11, alpha=0.6, ha='center')
plt.text(4, plt.gca().get_ylim()[1]*0.95, 'Originale', fontsize=11, alpha=0.6, ha='center')
plt.text(6, plt.gca().get_ylim()[1]*0.95, 'Sequel', fontsize=11, alpha=0.6, ha='center')

plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='center right')
plt.savefig(os.path.join(output_dir_dyn, "51_evoluzione_topologica.png"), dpi=300, bbox_inches='tight')
plt.close()

print("Grafico dell'evoluzione topologica salvato con successo.")