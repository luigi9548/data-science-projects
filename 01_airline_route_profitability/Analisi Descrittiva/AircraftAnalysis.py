import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np

df = pd.read_csv('airplane_dataset_imputato.csv')

order   = ['Airbus A320', 'Boeing 737-800', 'Airbus A350-900',
           'Boeing 787-9', 'Boeing 777-300ER', 'Airbus A380']
palette = sns.color_palette('Blues', len(order))

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Frequenza voli per Aircraft Type
# ═════════════════════════════════════════════════════════════════════════════
counts = df['Aircraft_Type'].value_counts().reindex(order)

fig1, ax1 = plt.subplots(figsize=(10, 5))
bars = ax1.bar(order, counts, color=palette, edgecolor='white', width=0.6)
ax1.set_title('Distribuzione dei voli per tipo di aeromobile', fontsize=13, fontweight='bold')
ax1.set_xlabel('Tipo di aeromobile')
ax1.set_ylabel('Numero di voli')
ax1.spines[['top', 'right']].set_visible(False)
for bar, val in zip(bars, counts):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
             f'{val:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax1.set_ylim(0, counts.max() * 1.15)
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig('fig_aircraft_freq.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_aircraft_freq.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Revenue medio vs Costo medio per Aircraft Type (barre gruppate)
# ═════════════════════════════════════════════════════════════════════════════
rev_mean  = df.groupby('Aircraft_Type')['Total_Revenue'].mean().reindex(order)
cost_mean = df.groupby('Aircraft_Type')['Total_Cost'].mean().reindex(order)

x     = np.arange(len(order))
width = 0.35

fig2, ax2 = plt.subplots(figsize=(11, 6))
bars_rev  = ax2.bar(x - width/2, rev_mean, width, label='Revenue medio (€)',
                    color='#42A5F5', edgecolor='white')
bars_cost = ax2.bar(x + width/2, cost_mean, width, label='Costo medio (€)',
                    color='#EF5350', edgecolor='white')
ax2.set_title('Revenue medio vs Costo medio per tipo di aeromobile',
              fontsize=13, fontweight='bold')
ax2.set_xlabel('Tipo di aeromobile')
ax2.set_ylabel('Valore medio (€)')
ax2.set_xticks(x)
ax2.set_xticklabels(order, rotation=15, ha='right')
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))
ax2.legend()
ax2.spines[['top', 'right']].set_visible(False)
for bar in bars_rev:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
             f'€{bar.get_height()/1000:.0f}k', ha='center', va='bottom', fontsize=8)
for bar in bars_cost:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
             f'€{bar.get_height()/1000:.0f}k', ha='center', va='bottom', fontsize=8)
plt.tight_layout()
plt.savefig('fig_aircraft_rev_cost.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_aircraft_rev_cost.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 3 – Heatmap utilizzo aeromobile per Route Category
# ═════════════════════════════════════════════════════════════════════════════
route_order = ['Short Haul', 'Medium Haul', 'Long Haul']
pivot = df.groupby(['Aircraft_Type', 'Route_Category']).size().unstack(fill_value=0)
pivot = pivot.reindex(index=order, columns=route_order)
pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

fig3, ax3 = plt.subplots(figsize=(9, 5))
sns.heatmap(pivot_pct, annot=True, fmt='.1f', cmap='Blues',
            linewidths=0.5, linecolor='white',
            annot_kws={'size': 11, 'weight': 'bold'},
            cbar_kws={'label': '% voli per aeromobile'}, ax=ax3)
ax3.set_title('Distribuzione % dei voli per aeromobile e Route Category',
              fontsize=13, fontweight='bold')
ax3.set_xlabel('Categoria di rotta')
ax3.set_ylabel('Tipo di aeromobile')
plt.tight_layout()
plt.savefig('fig_aircraft_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_aircraft_heatmap.png")