import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

df = pd.read_csv('airplane_dataset_imputato.csv')

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Distribuzione del Load Factor (istogramma + KDE)
# ═════════════════════════════════════════════════════════════════════════════
mean_lf   = df['Load_Factor'].mean()
median_lf = df['Load_Factor'].median()

fig1, ax1 = plt.subplots(figsize=(10, 5))
sns.histplot(df['Load_Factor'] * 100, bins=40, kde=True,
             color='#42A5F5', edgecolor='white', ax=ax1)
ax1.axvline(mean_lf * 100, color='red', linestyle='--', linewidth=1.5,
            label=f'Media = {mean_lf*100:.1f}%')
ax1.axvline(median_lf * 100, color='green', linestyle='-', linewidth=1.5,
            label=f'Mediana = {median_lf*100:.1f}%')
ax1.axvline(80, color='orange', linestyle=':', linewidth=1.5,
            label='Soglia 80%')
ax1.set_title('Distribuzione del Load Factor dei voli', fontsize=13, fontweight='bold')
ax1.set_xlabel('Load Factor (%)')
ax1.set_ylabel('Frequenza')
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.0f}%'))
ax1.legend()
ax1.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('fig_lf_dist.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_lf_dist.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Load Factor medio per Route Category e Season (heatmap)
# ═════════════════════════════════════════════════════════════════════════════
season_order = ['Low', 'Normal', 'Shoulder', 'Peak']
route_order  = ['Short Haul', 'Medium Haul', 'Long Haul']

pivot = df.groupby(['Route_Category', 'Season'])['Load_Factor'].mean().unstack()
pivot = pivot.reindex(index=route_order, columns=season_order) * 100

fig2, ax2 = plt.subplots(figsize=(9, 5))
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='Blues',
            linewidths=0.5, linecolor='white',
            annot_kws={'size': 11, 'weight': 'bold'},
            cbar_kws={'label': 'Load Factor (%)'}, ax=ax2)
ax2.set_title('Load Factor medio (%) per Route Category e Season',
              fontsize=13, fontweight='bold')
ax2.set_xlabel('Stagione')
ax2.set_ylabel('Categoria di rotta')
plt.tight_layout()
plt.savefig('fig_lf_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_lf_heatmap.png")