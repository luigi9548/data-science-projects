import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np

df = pd.read_csv('airplane_dataset_imputato.csv')

order   = ['Low', 'Normal', 'Shoulder', 'Peak']
palette = {'Low': '#EF5350', 'Normal': '#FFA726', 'Shoulder': '#42A5F5', 'Peak': '#66BB6A'}

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Frequenza voli per stagione
# ═════════════════════════════════════════════════════════════════════════════
counts = df['Season'].value_counts().reindex(order)

fig1, ax1 = plt.subplots(figsize=(8, 5))
bars = ax1.bar(order, counts, color=[palette[s] for s in order], edgecolor='white', width=0.55)
ax1.set_title('Distribuzione dei voli per stagione', fontsize=13, fontweight='bold')
ax1.set_xlabel('Stagione')
ax1.set_ylabel('Numero di voli')
ax1.spines[['top', 'right']].set_visible(False)
for bar, val in zip(bars, counts):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
             f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax1.set_ylim(0, counts.max() * 1.15)
plt.tight_layout()
plt.savefig('fig_season_freq.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_season_freq.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Load Factor medio e Revenue medio per stagione (doppio asse)
# ═════════════════════════════════════════════════════════════════════════════
lf_mean  = df.groupby('Season')['Load_Factor'].mean().reindex(order) * 100
rev_mean = df.groupby('Season')['Total_Revenue'].mean().reindex(order)

x     = np.arange(len(order))
width = 0.4

fig3, ax3 = plt.subplots(figsize=(10, 6))
ax3b = ax3.twinx()

bars_rev = ax3.bar(x, rev_mean, width, color='#42A5F5', edgecolor='white', label='Revenue medio (€)', zorder=2)
line_lf  = ax3b.plot(x, lf_mean, color='#FF7043', marker='o', linewidth=2.5,
                     markersize=8, label='Load Factor medio (%)', zorder=3)

ax3.set_title('Revenue medio e Load Factor per stagione', fontsize=13, fontweight='bold')
ax3.set_xlabel('Stagione')
ax3.set_ylabel('Revenue medio (€)', color='#42A5F5')
ax3b.set_ylabel('Load Factor (%)', color='#FF7043')
ax3.set_xticks(x)
ax3.set_xticklabels(order)
ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))
ax3b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:.0f}%'))
ax3.spines[['top']].set_visible(False)

# Etichette barre
for bar in bars_rev:
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
             f'€{bar.get_height()/1000:.0f}k', ha='center', va='bottom', fontsize=9)

# Etichette punti load factor
for xi, lf in zip(x, lf_mean):
    ax3b.text(xi, lf + 0.5, f'{lf:.1f}%', ha='center', va='bottom', fontsize=9,
              color='#FF7043', fontweight='bold')

# Legenda unificata
lines  = [plt.Rectangle((0,0),1,1, color='#42A5F5')] + line_lf
labels = ['Revenue medio (€)', 'Load Factor medio (%)']
ax3.legend(lines, labels, loc='upper left')

plt.tight_layout()
plt.savefig('fig_season_rev_lf.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_season_rev_lf.png")