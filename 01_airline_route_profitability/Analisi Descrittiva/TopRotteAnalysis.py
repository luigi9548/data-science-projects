import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

df = pd.read_csv('airplane_dataset_imputato.csv')

route_profit = df.groupby('Route')['Profit'].mean().sort_values()

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Profit medio per rotta (tutte le 30 rotte, barre orizzontali)
# ═════════════════════════════════════════════════════════════════════════════
colors = ['#EF5350' if v < 0 else '#42A5F5' for v in route_profit.values]

fig1, ax1 = plt.subplots(figsize=(10, 11))
bars = ax1.barh(route_profit.index, route_profit.values, color=colors, edgecolor='white')
ax1.axvline(0, color='black', linewidth=1.0, linestyle='-')
ax1.set_title('Profit medio per rotta', fontsize=13, fontweight='bold')
ax1.set_xlabel('Profit medio (€)')
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))
ax1.spines[['top', 'right']].set_visible(False)

for bar, val in zip(bars, route_profit.values):
    offset = 2000 if val >= 0 else -2000
    ha     = 'left' if val >= 0 else 'right'
    ax1.text(val + offset, bar.get_y() + bar.get_height()/2,
             f'€{val/1000:.0f}k', va='center', ha=ha, fontsize=8)

# Legenda manuale
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#42A5F5', label='Rotta in utile'),
                   Patch(facecolor='#EF5350', label='Rotta in perdita')]
ax1.legend(handles=legend_elements, loc='lower right')

plt.tight_layout()
plt.savefig('fig_route_profit.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_route_profit.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Top 10 e Bottom 10 rotte per Profit medio
# ═════════════════════════════════════════════════════════════════════════════
top10    = route_profit.tail(10)
bottom10 = route_profit.head(10)

fig2, (ax_top, ax_bot) = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle('Top 10 e Bottom 10 rotte per Profit medio', fontsize=13, fontweight='bold')

# Top 10
ax_top.barh(top10.index, top10.values, color='#42A5F5', edgecolor='white')
ax_top.axvline(0, color='black', linewidth=0.8)
ax_top.set_title('Top 10 rotte più redditizie', fontsize=11)
ax_top.set_xlabel('Profit medio (€)')
ax_top.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))
ax_top.spines[['top', 'right']].set_visible(False)
for bar, val in zip(ax_top.patches, top10.values):
    ax_top.text(val + 2000, bar.get_y() + bar.get_height()/2,
                f'€{val/1000:.0f}k', va='center', fontsize=9)

# Bottom 10
ax_bot.barh(bottom10.index, bottom10.values, color='#EF5350', edgecolor='white')
ax_bot.axvline(0, color='black', linewidth=0.8)
ax_bot.set_title('Bottom 10 rotte in perdita', fontsize=11)
ax_bot.set_xlabel('Profit medio (€)')
ax_bot.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))
ax_bot.spines[['top', 'right']].set_visible(False)
for bar, val in zip(ax_bot.patches, bottom10.values):
    offset = -2000
    ax_bot.text(val + offset, bar.get_y() + bar.get_height()/2,
                f'€{val/1000:.0f}k', va='center', ha='right', fontsize=9)

plt.tight_layout()
plt.savefig('fig_route_top_bottom.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_route_top_bottom.png")