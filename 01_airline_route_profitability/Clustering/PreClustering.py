import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── Caricamento e preprocessing ──────────────────────────────────────────────
df = pd.read_csv('airplane_dataset_imputato.csv')

# Feature engineering
df['Revenue_per_Passenger'] = df['Total_Revenue'] / df['Passengers']
df['Cost_per_Passenger']    = df['Total_Cost']    / df['Passengers']
df['Fuel_Cost_Ratio']       = df['Fuel_Cost']     / df['Total_Cost']

# Feature candidate finali
features = [
    'Flight_Hours', 'Load_Factor', 'Passengers',
    'Profit_Margin', 'Fuel_Cost_Ratio',
    'Revenue_per_Passenger', 'Cost_per_Passenger'
]
labels = [
    'Ore di volo', 'Load Factor', 'Passeggeri',
    'Profit Margin (%)', 'Quota Carburante',
    'Ricavo per Passeggero (€)', 'Costo per Passeggero (€)'
]

# ── Figura 4.1 – Distribuzione delle feature candidate ───────────────────────
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
axes = axes.flatten()
colors = ['#2E74B5','#2E74B5','#2E74B5','#2E74B5','#2E74B5',
          '#E63946','#4CAF50','#FF9800','#9C27B0']

for i, (feat, lbl, col) in enumerate(zip(features, labels, colors)):
    axes[i].hist(df[feat], bins=40, color=col, alpha=0.75,
                 edgecolor='white', linewidth=0.3)
    axes[i].set_title(lbl, fontsize=11, fontweight='bold', pad=6)
    axes[i].set_ylabel('Frequenza', fontsize=9)
    axes[i].spines[['top', 'right']].set_visible(False)
    axes[i].tick_params(labelsize=8)
    axes[i].axvline(df[feat].mean(), color='red', linestyle='--',
                    linewidth=1, alpha=0.7)

# Nasconde il 9° subplot (griglia 3x3 con 7 feature)
axes[7].set_visible(False)
axes[8].set_visible(False)

plt.suptitle('Distribuzione delle Feature Candidate per il Clustering',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('fig_distributions.png', dpi=150, bbox_inches='tight')
plt.close()


# ── Figura 4.2 – Matrice di correlazione di Pearson ──────────────────────────
corr_matrix = df[features].corr()

features_final = [
    'Flight_Hours', 'Load_Factor', 'Passengers',
    'Profit_Margin', 'Fuel_Cost_Ratio',
    'Revenue_per_Passenger', 'Cost_per_Passenger'
]
tick_labels = [
    'Ore volo', 'Load F.', 'Passeggeri',
    'Prof. Margin', 'Quota Carb.', 'Ric/Pass', 'Costo/Pass'
]

corr_matrix = df[features_final].corr()

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlBu_r', center=0, vmin=-1, vmax=1, ax=ax,
            annot_kws={'size': 11},
            xticklabels=tick_labels,
            yticklabels=tick_labels)
ax.set_title('Matrice di Correlazione di Pearson – Feature Candidate',
             fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('fig_correlation.png', dpi=150, bbox_inches='tight')
plt.close()


# ── Standardizzazione e PCA ──────────────────────────────────────────────────
X        = df[features].values
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca_full = PCA()
pca_full.fit(X_scaled)
explained   = pca_full.explained_variance_ratio_
cumulative  = np.cumsum(explained)
n_comp      = len(explained)

pca3    = PCA(n_components=3)
X_pca   = pca3.fit_transform(X_scaled)
loadings = pd.DataFrame(
    pca3.components_.T,
    index=features,
    columns=['PC1', 'PC2', 'PC3']
)


# ── Figura 4.3 – Scree plot + varianza cumulativa ────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.bar(range(1, n_comp+1), explained*100,
        color='#2E74B5', alpha=0.8, edgecolor='white')
ax1.plot(range(1, n_comp+1), explained*100, 'o-',
         color='#E63946', linewidth=2, markersize=6)
ax1.set_xlabel('Componente Principale', fontsize=11)
ax1.set_ylabel('Varianza Spiegata (%)', fontsize=11)
ax1.set_title('Scree Plot', fontsize=13, fontweight='bold')
ax1.spines[['top', 'right']].set_visible(False)
for i, v in enumerate(explained*100):
    ax1.text(i+1, v+0.3, f'{v:.1f}%', ha='center',
             fontsize=8, color='#2E74B5', fontweight='bold')

ax2.plot(range(1, n_comp+1), cumulative*100, 'o-',
         color='#2E74B5', linewidth=2.5, markersize=7)
ax2.fill_between(range(1, n_comp+1), cumulative*100,
                 alpha=0.15, color='#2E74B5')
ax2.axhline(80, color='#E63946', linestyle='--',
            linewidth=1.5, label='Soglia 80%')
ax2.axhline(90, color='#FF9800', linestyle='--',
            linewidth=1.5, label='Soglia 90%')
ax2.set_xlabel('Numero di Componenti', fontsize=11)
ax2.set_ylabel('Varianza Cumulativa (%)', fontsize=11)
ax2.set_title('Varianza Cumulativa Spiegata', fontsize=13, fontweight='bold')
ax2.legend(fontsize=9)
ax2.spines[['top', 'right']].set_visible(False)
ax2.set_ylim(0, 105)
for i, v in enumerate(cumulative*100):
    ax2.text(i+1, v+1.5, f'{v:.1f}%', ha='center', fontsize=8, color='#333')

plt.tight_layout()
plt.savefig('fig_pca_scree.png', dpi=150, bbox_inches='tight')
plt.close()


# ── Figura 4.4 – Heatmap dei loadings PCA ────────────────────────────────────
loading_labels = [
    'Ore di volo', 'Load Factor', 'Passeggeri',
    'Profit Margin', 'Quota Carburante',
    'Ricavo/Passeggero', 'Costo/Passeggero'
]

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(loadings, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, vmin=-1, vmax=1, ax=ax,
            annot_kws={'size': 11},
            xticklabels=['PC1', 'PC2', 'PC3'],
            yticklabels=loading_labels)
ax.set_title('Heatmap dei Loadings PCA (3 componenti)',
             fontsize=13, fontweight='bold', pad=10)
plt.tight_layout()
plt.savefig('fig_pca_loadings.png', dpi=150, bbox_inches='tight')
plt.close()


# ── Figura 4.5 – Scatter nello spazio PCA colorato per Route_Category ────────
color_map = {
    'Long Haul':   '#2E74B5',
    'Medium Haul': '#4CAF50',
    'Short Haul':  '#E63946'
}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (xpc, ypc, xl, yl) in zip(axes, [
    (0, 1, 'PC1 (54.6%)', 'PC2 (25.2%)'),
    (0, 2, 'PC1 (54.6%)', 'PC3 (10.7%)')
]):
    for cat, col in color_map.items():
        mask = df['Route_Category'] == cat
        ax.scatter(X_pca[mask, xpc], X_pca[mask, ypc],
                   c=col, alpha=0.3, s=5, label=cat, rasterized=True)
    ax.set_xlabel(xl, fontsize=10)
    ax.set_ylabel(yl, fontsize=10)
    ax.set_title(f'{xl} vs {yl}', fontsize=11, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=8, markerscale=3)

plt.suptitle('Spazio PCA – colorato per categoria di rotta',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_pca_scatter.png', dpi=150, bbox_inches='tight')
plt.close()