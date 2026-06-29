import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.neighbors import NearestNeighbors

# ── Caricamento e preprocessing ──────────────────────────────────────────────
df = pd.read_csv('airplane_dataset_imputato.csv')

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


# ── Figura 4.11 – k-Distance Plot ────────────────────────────────────────────
nbrs       = NearestNeighbors(n_neighbors=20).fit(X_pca)
distances, _ = nbrs.kneighbors(X_pca)
k_distances  = np.sort(distances[:, -1])[::-1]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(k_distances, color='#2E74B5', linewidth=1.5)
ax.axhline(0.6, color='#E63946', linestyle='--', linewidth=2, label='eps = 0.6')
ax.set_xlabel('Punti ordinati per distanza decrescente', fontsize=11)
ax.set_ylabel('Distanza dal 20° vicino', fontsize=11)
ax.set_title('k-Distance Plot (k=20) – Selezione di eps', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('fig_dbscan_kdist.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_dbscan_kdist.png salvata")


# ── Grid Search eps x min_samples ────────────────────────────────────────────
eps_values         = np.arange(0.3, 1.1, 0.1)
min_samples_values = [3, 5, 7, 10, 15, 20]

sil_matrix = np.full((len(eps_values), len(min_samples_values)), np.nan)
nc_matrix  = np.full((len(eps_values), len(min_samples_values)), 0)
results    = []

for i, eps in enumerate(eps_values):
    for j, ms in enumerate(min_samples_values):
        db     = DBSCAN(eps=round(eps, 2), min_samples=ms)
        lbl    = db.fit_predict(X_pca)
        nc     = len(set(lbl)) - (1 if -1 in lbl else 0)
        n_noise    = np.sum(lbl == -1)
        noise_pct  = n_noise / len(lbl) * 100
        nc_matrix[i, j] = nc
        if nc >= 2 and noise_pct < 30:
            sil = silhouette_score(X_pca, lbl)
            sil_matrix[i, j] = sil
            results.append({
                'eps': round(eps, 2), 'min_samples': ms,
                'n_clusters': nc, 'n_noise': n_noise,
                'noise_pct': round(noise_pct, 2), 'silhouette': round(sil, 4)
            })

res_df = pd.DataFrame(results).sort_values('silhouette', ascending=False)

print("\n" + "=" * 65)
print("GRID SEARCH DBSCAN – TOP 15 CONFIGURAZIONI")
print("=" * 65)
print(f"{'eps':<8} {'min_samples':<14} {'n_clusters':<12} {'n_noise':<10} {'noise_%':<10} {'silhouette'}")
print("-" * 65)
for _, row in res_df.head(15).iterrows():
    print(f"{row['eps']:<8} {int(row['min_samples']):<14} {int(row['n_clusters']):<12} "
          f"{int(row['n_noise']):<10} {row['noise_pct']:<10} {row['silhouette']}")


# ── Figura 4.12 – Heatmap Grid Search ────────────────────────────────────────
eps_labels = [f'{e:.1f}' for e in eps_values]
ms_labels  = [str(m) for m in min_samples_values]
opt_i      = list(eps_values).index(min(eps_values, key=lambda e: abs(e - 0.6)))
opt_j      = min_samples_values.index(20)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

im1 = ax1.imshow(sil_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=0.35)
ax1.set_xticks(range(len(min_samples_values)))
ax1.set_xticklabels(ms_labels, fontsize=10)
ax1.set_yticks(range(len(eps_values)))
ax1.set_yticklabels(eps_labels, fontsize=10)
ax1.set_xlabel('min_samples', fontsize=11)
ax1.set_ylabel('eps', fontsize=11)
ax1.set_title('Silhouette Score (Grid Search)', fontsize=12, fontweight='bold')
plt.colorbar(im1, ax=ax1)
for i in range(len(eps_values)):
    for j in range(len(min_samples_values)):
        val = sil_matrix[i, j]
        txt = f'{val:.2f}' if not np.isnan(val) else '—'
        ax1.text(j, i, txt, ha='center', va='center',
                 fontsize=8, color='black')
rect1 = plt.Rectangle((opt_j - 0.5, opt_i - 0.5), 1, 1,
                       fill=False, edgecolor='#2E74B5', linewidth=3)
ax1.add_patch(rect1)

im2 = ax2.imshow(nc_matrix, cmap='Blues', aspect='auto', vmin=0, vmax=20)
ax2.set_xticks(range(len(min_samples_values)))
ax2.set_xticklabels(ms_labels, fontsize=10)
ax2.set_yticks(range(len(eps_values)))
ax2.set_yticklabels(eps_labels, fontsize=10)
ax2.set_xlabel('min_samples', fontsize=11)
ax2.set_ylabel('eps', fontsize=11)
ax2.set_title('Numero di Cluster Trovati', fontsize=12, fontweight='bold')
plt.colorbar(im2, ax=ax2)
for i in range(len(eps_values)):
    for j in range(len(min_samples_values)):
        ax2.text(j, i, str(int(nc_matrix[i, j])), ha='center', va='center',
                 fontsize=8, color='white' if nc_matrix[i, j] > 10 else 'black')
rect2 = plt.Rectangle((opt_j - 0.5, opt_i - 0.5), 1, 1,
                       fill=False, edgecolor='#E63946', linewidth=3)
ax2.add_patch(rect2)

plt.suptitle('Grid Search DBSCAN – eps × min_samples', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_dbscan_gridsearch.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_dbscan_gridsearch.png salvata")


# ── DBSCAN ottimale: eps=0.6, min_samples=20 ─────────────────────────────────
db     = DBSCAN(eps=0.6, min_samples=20)
labels = db.fit_predict(X_pca)
df['Cluster'] = labels

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise    = np.sum(labels == -1)

print("\n" + "=" * 55)
print("RISULTATI DBSCAN (eps=0.6, min_samples=20)")
print("=" * 55)
print(f"\nN. cluster:     {n_clusters}")
print(f"N. noise:       {n_noise} ({n_noise/len(labels)*100:.2f}%)")
print(f"Silhouette:     {silhouette_score(X_pca, labels):.4f}")

print("\n--- DIMENSIONE CLUSTER ---")
for c, n in df['Cluster'].value_counts().sort_index().items():
    label = 'Noise' if c == -1 else f'Cluster {c}'
    print(f"  {label}: {n} voli ({n/len(df)*100:.1f}%)")

no_noise = df[df['Cluster'] != -1]
noise    = df[df['Cluster'] == -1]

print("\n--- PROFILO MEDIO FEATURE (senza noise) ---")
print(no_noise.groupby('Cluster')[features].mean().round(3).T.to_string())

print("\n--- PROFILO ECONOMICO MEDIO ---")
print(no_noise.groupby('Cluster')[
    ['Total_Revenue', 'Total_Cost', 'Profit', 'Profit_Margin']
].mean().round(2).to_string())

print("\n--- PROFIT MARGIN – STATISTICHE DESCRITTIVE ---")
print(df.groupby('Cluster')['Profit_Margin'].describe().round(2).to_string())

print("\n--- COMPOSIZIONE PER ROUTE CATEGORY (%) ---")
print((pd.crosstab(no_noise['Cluster'], no_noise['Route_Category'],
                   normalize='index') * 100).round(1).to_string())

print("\n--- COMPOSIZIONE PER STAGIONE (%) ---")
print((pd.crosstab(no_noise['Cluster'], no_noise['Season'],
                   normalize='index') * 100).round(1).to_string())

print("\n--- COMPOSIZIONE PER TIPO AEROMOBILE (%) ---")
print((pd.crosstab(no_noise['Cluster'], no_noise['Aircraft_Type'],
                   normalize='index') * 100).round(1).to_string())

print("\n--- TOP 5 ROTTE PER PROFIT MARGIN MEDIO ---")
for c in [0, 1]:
    top = (df[df['Cluster'] == c]
           .groupby('Route')['Profit_Margin']
           .mean()
           .sort_values(ascending=False)
           .head(5)
           .round(1))
    print(f"\n  Cluster {c}:")
    for route, val in top.items():
        print(f"    {route}: {val}%")

print("\n--- PROFILO PUNTI NOISE ---")
print(f"  N. noise: {len(noise)}")
print(f"  Profit Margin medio: {noise['Profit_Margin'].mean():.2f}%")
print(f"  Load Factor medio:   {noise['Load_Factor'].mean():.3f}")
print(f"  Stagione:")
print(noise['Season'].value_counts().to_string())
print(f"  Route Category:")
print(noise['Route_Category'].value_counts().to_string())


# ── Figura 4.13 – Scatter PCA ─────────────────────────────────────────────────
cluster_colors = {-1: '#AAAAAA', 0: '#2E74B5', 1: '#E63946'}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (xpc, ypc, xl, yl) in zip(axes, [
    (0, 1, 'PC1 (54.6%)', 'PC2 (25.2%)'),
    (0, 2, 'PC1 (54.6%)', 'PC3 (10.7%)')
]):
    for c in [0, 1]:
        mask = labels == c
        ax.scatter(X_pca[mask, xpc], X_pca[mask, ypc],
                   c=cluster_colors[c], alpha=0.25, s=8,
                   label=f'Cluster {c} ({mask.sum()})', rasterized=True)
    mask_noise = labels == -1
    ax.scatter(X_pca[mask_noise, xpc], X_pca[mask_noise, ypc],
               c='#AAAAAA', alpha=0.8, s=25, marker='x',
               label=f'Noise ({mask_noise.sum()})', zorder=5)
    ax.set_xlabel(xl, fontsize=11)
    ax.set_ylabel(yl, fontsize=11)
    ax.set_title(f'DBSCAN – {xl} vs {yl}', fontsize=12, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=8, markerscale=2)

plt.suptitle('Visualizzazione Cluster DBSCAN nello Spazio PCA\n(eps=0.6, min_samples=20)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_dbscan_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_dbscan_scatter.png salvata")


# ── Figura 4.14 – Heatmap profili + Boxplot ───────────────────────────────────
profile        = no_noise.groupby('Cluster')[features].mean()
profile_scaled = pd.DataFrame(
    StandardScaler().fit_transform(profile),
    index=['Cluster 0', 'Cluster 1'],
    columns=['Ore volo', 'Load Factor', 'Passeggeri',
             'Profit Margin', 'Quota Carb.', 'Ric/Pass', 'Costo/Pass']
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

sns.heatmap(profile_scaled, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, ax=ax1, annot_kws={'size': 12},
            linewidths=0.5, linecolor='white')
ax1.set_title('Profili Cluster DBSCAN – Medie Standardizzate',
              fontsize=12, fontweight='bold', pad=10)
ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0, fontsize=10)
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=20, ha='right', fontsize=9)

bp = ax2.boxplot(
    [df[df['Cluster'] == c]['Profit_Margin'].values for c in [0, 1]],
    patch_artist=True,
    medianprops={'color': 'black', 'linewidth': 2}
)
for patch, col in zip(bp['boxes'], ['#2E74B5', '#E63946']):
    patch.set_facecolor(col)
    patch.set_alpha(0.75)
noise_pm = df[df['Cluster'] == -1]['Profit_Margin'].values
ax2.scatter(np.ones(len(noise_pm)) * 2.8, noise_pm,
            c='#AAAAAA', alpha=0.7, s=30, zorder=5, label='Noise')
ax2.set_xticklabels(['Cluster 0', 'Cluster 1'], fontsize=10)
ax2.set_ylabel('Profit Margin (%)', fontsize=11)
ax2.set_title('Distribuzione Profit Margin', fontsize=12, fontweight='bold')
ax2.spines[['top', 'right']].set_visible(False)
ax2.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax2.legend(fontsize=9)

plt.suptitle('Caratterizzazione Cluster DBSCAN', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_dbscan_profile.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_dbscan_profile.png salvata")


# ── Figura 4.15 – Silhouette Plot ────────────────────────────────────────────
labels_no_noise = labels[labels != -1]
X_pca_no_noise  = X_pca[labels != -1]
sil_vals        = silhouette_samples(X_pca_no_noise, labels_no_noise)
avg_sil         = silhouette_score(X_pca_no_noise, labels_no_noise)

fig, ax = plt.subplots(figsize=(9, 5))
y_lower = 10
for c, col in zip([0, 1], ['#2E74B5', '#E63946']):
    c_sil   = np.sort(sil_vals[labels_no_noise == c])
    size    = c_sil.shape[0]
    y_upper = y_lower + size
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, c_sil,
                     facecolor=col, alpha=0.75)
    ax.text(-0.05, y_lower + 0.5 * size, f'C{c}',
            fontsize=10, fontweight='bold')
    y_lower = y_upper + 10

ax.axvline(avg_sil, color='#E63946', linestyle='--', linewidth=2,
           label=f'Silhouette medio = {avg_sil:.4f}')
ax.set_xlabel('Coefficiente di Silhouette', fontsize=11)
ax.set_ylabel('Cluster', fontsize=11)
ax.set_title('Silhouette Plot – DBSCAN (eps=0.6, min_samples=20)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('fig_dbscan_silhouette.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig_dbscan_silhouette.png salvata")