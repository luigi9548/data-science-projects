import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

# ── Caricamento e preprocessing ──────────────────────────────────────────────
df = pd.read_csv('airplane_dataset_imputato.csv')

df['Ancillary_Revenue'] = df['Ancillary_Revenue'].fillna(0)
df['Catering_Cost']     = df['Catering_Cost'].fillna(0)
df['Handling_Cost']     = df['Handling_Cost'].fillna(0)

df['Revenue_per_Passenger'] = df['Total_Revenue'] / df['Passengers']
df['Cost_per_Passenger']    = df['Total_Cost']    / df['Passengers']
df['Fuel_Cost_Ratio']       = df['Fuel_Cost']     / df['Total_Cost']

features = ['Flight_Hours', 'Load_Factor', 'Passengers',
            'Profit_Margin', 'Fuel_Cost_Ratio',
            'Revenue_per_Passenger', 'Cost_per_Passenger']

X        = df[features].values
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca3  = PCA(n_components=3)
X_pca = pca3.fit_transform(X_scaled)

cluster_colors = ['#2E74B5', '#E63946', '#4CAF50', '#FF9800']

# ── Elbow + Silhouette per k=2..9 ────────────────────────────────────────────
wcss       = []
sil_scores = []
K_range    = range(2, 10)

for k in K_range:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_pca)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca, labels))

print("=" * 55)
print("WCSS E SILHOUETTE PER K = 2..9")
print("=" * 55)
print(f"{'k':<5} {'WCSS':>12} {'Var% WCSS':>12} {'Silhouette':>12}")
print("-" * 55)
for i, k in enumerate(K_range):
    var = f"-{(wcss[i-1]-wcss[i])/wcss[i-1]*100:.2f}%" if i > 0 else "—"
    print(f"{k:<5} {wcss[i]:>12.2f} {var:>12} {sil_scores[i]:>12.4f}")

# ── K-Means definitivo k=4 ───────────────────────────────────────────────────
km     = KMeans(n_clusters=4, random_state=42, n_init=10)
labels = km.fit_predict(X_pca)
df['Cluster'] = labels

print("\n" + "=" * 55)
print("RISULTATI K-MEANS (k=4)")
print("=" * 55)

print(f"\nSilhouette Score globale: {silhouette_score(X_pca, labels):.4f}")

print("\n--- DIMENSIONE CLUSTER ---")
sizes = df['Cluster'].value_counts().sort_index()
for c, n in sizes.items():
    print(f"  Cluster {c}: {n} voli ({n/len(df)*100:.1f}%)")

print("\n--- PROFILO MEDIO FEATURE ---")
print(df.groupby('Cluster')[features].mean().round(3).T.to_string())

print("\n--- PROFILO ECONOMICO MEDIO ---")
econ = df.groupby('Cluster')[['Total_Revenue','Total_Cost','Profit','Profit_Margin']].mean().round(2)
print(econ.to_string())

print("\n--- PROFIT MARGIN – STATISTICHE DESCRITTIVE ---")
print(df.groupby('Cluster')['Profit_Margin'].describe().round(2).to_string())

print("\n--- COMPOSIZIONE PER ROUTE CATEGORY (%) ---")
rc = (pd.crosstab(df['Cluster'], df['Route_Category'], normalize='index') * 100).round(1)
print(rc.to_string())

print("\n--- COMPOSIZIONE PER STAGIONE (%) ---")
sea = (pd.crosstab(df['Cluster'], df['Season'], normalize='index') * 100).round(1)
print(sea.to_string())

print("\n--- COMPOSIZIONE PER TIPO AEROMOBILE (%) ---")
ac = (pd.crosstab(df['Cluster'], df['Aircraft_Type'], normalize='index') * 100).round(1)
print(ac.to_string())

print("\n--- TOP 5 ROTTE PER PROFIT MARGIN MEDIO ---")
for c in range(4):
    top = df[df['Cluster'] == c].groupby('Route')['Profit_Margin'].mean().sort_values(ascending=False).head(5).round(1)
    print(f"\n  Cluster {c}:")
    for route, val in top.items():
        print(f"    {route}: {val}%")

# ── Figura 4.6 – Elbow Method + Silhouette Score ─────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(list(K_range), wcss, 'o-', color='#2E74B5', linewidth=2.5, markersize=8)
ax1.fill_between(list(K_range), wcss, alpha=0.08, color='#2E74B5')
ax1.axvline(x=4, color='#E63946', linestyle='--', linewidth=1.8, label='k ottimale = 4')
ax1.set_xlabel('Numero di Cluster (k)', fontsize=11)
ax1.set_ylabel('WCSS (Inertia)', fontsize=11)
ax1.set_title('Elbow Method', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10)
ax1.spines[['top', 'right']].set_visible(False)
ax1.set_xticks(list(K_range))
for k, w in zip(K_range, wcss):
    ax1.annotate(f'{w:.0f}', (k, w), textcoords='offset points',
                 xytext=(0, 10), ha='center', fontsize=8, color='#333')

ax2.plot(list(K_range), sil_scores, 's-', color='#4CAF50', linewidth=2.5, markersize=8)
ax2.fill_between(list(K_range), sil_scores, alpha=0.08, color='#4CAF50')
ax2.axvline(x=2, color='#E63946', linestyle='--', linewidth=1.8, label='Silhouette max = 2')
ax2.set_xlabel('Numero di Cluster (k)', fontsize=11)
ax2.set_ylabel('Silhouette Score', fontsize=11)
ax2.set_title('Silhouette Score per k', fontsize=13, fontweight='bold')
ax2.legend(fontsize=10)
ax2.spines[['top', 'right']].set_visible(False)
ax2.set_xticks(list(K_range))
for k, s in zip(K_range, sil_scores):
    ax2.annotate(f'{s:.3f}', (k, s), textcoords='offset points',
                 xytext=(0, 8), ha='center', fontsize=8, color='#333')

plt.suptitle('Selezione del Numero Ottimale di Cluster – K-Means',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_kmeans_elbow.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nfig_kmeans_elbow.png salvata")

# ── Figura 4.7 – Scatter PCA colorato per cluster ────────────────────────────
cluster_names = ['Cluster 0 – Long Haul Maturo', 'Cluster 1 – Short Haul Leggero',
                 'Cluster 2 – Rotte in Perdita', 'Cluster 3 – High Yield']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (xpc, ypc, xl, yl) in zip(axes, [
    (0, 1, 'PC1 (54.6%)', 'PC2 (25.2%)'),
    (0, 2, 'PC1 (54.6%)', 'PC3 (10.7%)')
]):
    for c, (col, name) in enumerate(zip(cluster_colors, cluster_names)):
        mask = labels == c
        ax.scatter(X_pca[mask, xpc], X_pca[mask, ypc],
                   c=col, alpha=0.3, s=8, label=name, rasterized=True)
    centroids = km.cluster_centers_
    ax.scatter(centroids[:, xpc], centroids[:, ypc],
               c=cluster_colors, s=180, marker='*',
               edgecolors='black', linewidth=0.8, zorder=5)
    ax.set_xlabel(xl, fontsize=11)
    ax.set_ylabel(yl, fontsize=11)
    ax.set_title(f'K-Means (k=4) – {xl} vs {yl}', fontsize=12, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=8, markerscale=2, loc='upper left')

plt.suptitle('Visualizzazione Cluster K-Means nello Spazio PCA',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_kmeans_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_kmeans_scatter.png salvata")

# ── Figura 4.8 – Heatmap profili medi standardizzati ─────────────────────────
profile        = df.groupby('Cluster')[features].mean()
profile_scaled = pd.DataFrame(
    StandardScaler().fit_transform(profile),
    index=[f'Cluster {i}' for i in range(4)],
    columns=['Ore volo', 'Load Factor', 'Passeggeri',
             'Profit Margin', 'Quota Carb.', 'Ric/Pass', 'Costo/Pass']
)

fig, ax = plt.subplots(figsize=(11, 4))
sns.heatmap(profile_scaled, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, ax=ax, annot_kws={'size': 11},
            linewidths=0.5, linecolor='white')
ax.set_title('Profili dei Cluster K-Means – Medie Standardizzate',
             fontsize=13, fontweight='bold', pad=10)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right', fontsize=10)
plt.tight_layout()
plt.savefig('fig_kmeans_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_kmeans_heatmap.png salvata")

# ── Figura 4.9 – Boxplot Profit Margin + Composizione Route Category ──────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

bp = axes[0].boxplot(
    [df[df['Cluster'] == c]['Profit_Margin'].values for c in range(4)],
    patch_artist=True,
    medianprops={'color': 'black', 'linewidth': 2}
)
for patch, col in zip(bp['boxes'], cluster_colors):
    patch.set_facecolor(col)
    patch.set_alpha(0.75)
axes[0].set_xticklabels([f'Cluster {i}' for i in range(4)], fontsize=10)
axes[0].set_ylabel('Profit Margin (%)', fontsize=11)
axes[0].set_title('Distribuzione Profit Margin per Cluster',
                  fontsize=12, fontweight='bold')
axes[0].spines[['top', 'right']].set_visible(False)
axes[0].axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)

rc_pct = pd.crosstab(df['Cluster'], df['Route_Category'], normalize='index') * 100
rc_pct.index = [f'Cluster {i}' for i in range(4)]
rc_pct.plot(kind='bar', ax=axes[1],
            color=['#2E74B5', '#4CAF50', '#E63946'],
            alpha=0.8, edgecolor='white', width=0.6)
axes[1].set_xlabel('')
axes[1].set_ylabel('Percentuale (%)', fontsize=11)
axes[1].set_title('Composizione per Categoria di Rotta',
                  fontsize=12, fontweight='bold')
axes[1].legend(title='Route Category', fontsize=9)
axes[1].spines[['top', 'right']].set_visible(False)
axes[1].tick_params(axis='x', rotation=15)

plt.suptitle('Caratterizzazione dei Cluster K-Means', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_kmeans_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_kmeans_boxplot.png salvata")

# ── Figura 4.10 – Silhouette Plot ────────────────────────────────────────────
sil_vals = silhouette_samples(X_pca, labels)
avg_sil  = silhouette_score(X_pca, labels)

fig, ax = plt.subplots(figsize=(9, 6))
y_lower = 10
for c in range(4):
    c_sil   = np.sort(sil_vals[labels == c])
    size    = c_sil.shape[0]
    y_upper = y_lower + size
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, c_sil,
                     facecolor=cluster_colors[c], alpha=0.75)
    ax.text(-0.05, y_lower + 0.5 * size, f'C{c}',
            fontsize=10, fontweight='bold')
    y_lower = y_upper + 10

ax.axvline(avg_sil, color='#E63946', linestyle='--', linewidth=2,
           label=f'Silhouette medio = {avg_sil:.4f}')
ax.set_xlabel('Coefficiente di Silhouette', fontsize=11)
ax.set_ylabel('Cluster', fontsize=11)
ax.set_title('Silhouette Plot – K-Means (k=4)', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('fig_kmeans_silhouette.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_kmeans_silhouette.png salvata")