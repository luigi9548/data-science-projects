import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np

df = pd.read_csv('airplane_dataset_imputato.csv')

order   = ['Short Haul', 'Medium Haul', 'Long Haul']
palette = {'Short Haul': '#EF5350', 'Medium Haul': '#42A5F5', 'Long Haul': '#66BB6A'}

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Frequenza dei voli per Route Category
# ═════════════════════════════════════════════════════════════════════════════
counts = df['Route_Category'].value_counts().reindex(order)

fig1, ax1 = plt.subplots(figsize=(8, 5))
bars = ax1.bar(order, counts, color=[palette[c] for c in order], edgecolor='white', width=0.55)
ax1.set_title('Distribuzione dei voli per Route Category', fontsize=13, fontweight='bold')
ax1.set_xlabel('Categoria di rotta')
ax1.set_ylabel('Numero di voli')
ax1.spines[['top', 'right']].set_visible(False)
for bar, val in zip(bars, counts):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
             f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax1.set_ylim(0, counts.max() * 1.15)
plt.tight_layout()
plt.savefig('fig_route_freq.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_route_freq.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Revenue medio vs Costo medio per categoria (barre gruppate)
# ═════════════════════════════════════════════════════════════════════════════
rev_mean  = df.groupby('Route_Category')['Total_Revenue'].mean().reindex(order)
cost_mean = df.groupby('Route_Category')['Total_Cost'].mean().reindex(order)

x     = np.arange(len(order))
width = 0.35

fig4, ax4 = plt.subplots(figsize=(10, 6))
bars_rev  = ax4.bar(x - width/2, rev_mean, width, label='Revenue medio', color='#42A5F5', edgecolor='white')
bars_cost = ax4.bar(x + width/2, cost_mean, width, label='Costo medio', color='#EF5350', edgecolor='white')
ax4.set_title('Revenue medio vs Costo medio per Route Category', fontsize=13, fontweight='bold')
ax4.set_xlabel('Categoria di rotta')
ax4.set_ylabel('Valore medio (€)')
ax4.set_xticks(x)
ax4.set_xticklabels(order)
ax4.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))
ax4.legend()
ax4.spines[['top', 'right']].set_visible(False)
for bar in bars_rev:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
             f'€{bar.get_height()/1000:.0f}k', ha='center', va='bottom', fontsize=9)
for bar in bars_cost:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
             f'€{bar.get_height()/1000:.0f}k', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('fig_route_rev_cost.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_route_rev_cost.png")