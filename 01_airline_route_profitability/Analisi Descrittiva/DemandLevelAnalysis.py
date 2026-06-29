import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np

df = pd.read_csv('airplane_dataset_imputato.csv')

order   = ['Medium', 'High']
palette = {'Medium': '#FFA726', 'High': '#66BB6A'}

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Frequenza voli per Demand Level
# ═════════════════════════════════════════════════════════════════════════════
counts = df['Demand_Level'].value_counts().reindex(order)

fig1, ax1 = plt.subplots(figsize=(7, 5))
bars = ax1.bar(order, counts, color=[palette[d] for d in order], edgecolor='white', width=0.45)
ax1.set_title('Distribuzione dei voli per Demand Level', fontsize=13, fontweight='bold')
ax1.set_xlabel('Livello di domanda')
ax1.set_ylabel('Numero di voli')
ax1.spines[['top', 'right']].set_visible(False)
for bar, val in zip(bars, counts):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
             f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax1.set_ylim(0, counts.max() * 1.15)
plt.tight_layout()
plt.savefig('fig_demand_freq.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_demand_freq.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Revenue medio vs Costo medio per Demand Level (barre gruppate)
# ═════════════════════════════════════════════════════════════════════════════
rev_mean  = df.groupby('Demand_Level')['Total_Revenue'].mean().reindex(order)
cost_mean = df.groupby('Demand_Level')['Total_Cost'].mean().reindex(order)
lf_mean   = df.groupby('Demand_Level')['Load_Factor'].mean().reindex(order) * 100

x     = np.arange(len(order))
width = 0.35

fig2, ax2 = plt.subplots(figsize=(9, 6))
ax2b = ax2.twinx()

bars_rev  = ax2.bar(x - width/2, rev_mean, width, label='Revenue medio (€)',
                    color='#42A5F5', edgecolor='white')
bars_cost = ax2.bar(x + width/2, cost_mean, width, label='Costo medio (€)',
                    color='#EF5350', edgecolor='white')
line_lf   = ax2b.plot(x, lf_mean, color='#7E57C2', marker='o', linewidth=2.5,
                      markersize=9, label='Load Factor medio (%)', zorder=3)

ax2.set_title('Revenue medio, Costo medio e Load Factor per Demand Level',
              fontsize=12, fontweight='bold')
ax2.set_xlabel('Livello di domanda')
ax2.set_ylabel('Valore medio (€)', color='#1565C0')
ax2b.set_ylabel('Load Factor (%)', color='#7E57C2')
ax2.set_xticks(x)
ax2.set_xticklabels(order)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))
ax2b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:.0f}%'))
ax2.spines[['top']].set_visible(False)

for bar in bars_rev:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
             f'€{bar.get_height()/1000:.0f}k', ha='center', va='bottom', fontsize=9)
for bar in bars_cost:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
             f'€{bar.get_height()/1000:.0f}k', ha='center', va='bottom', fontsize=9)
for xi, lf in zip(x, lf_mean):
    ax2b.text(xi, lf + 0.5, f'{lf:.1f}%', ha='center', va='bottom',
              fontsize=9, color='#7E57C2', fontweight='bold')

lines  = [plt.Rectangle((0,0),1,1, color='#42A5F5'),
          plt.Rectangle((0,0),1,1, color='#EF5350')] + line_lf
labels = ['Revenue medio (€)', 'Costo medio (€)', 'Load Factor medio (%)']
ax2.legend(lines, labels, loc='upper left')

plt.tight_layout()
plt.savefig('fig_demand_rev_cost_lf.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_demand_rev_cost_lf.png")