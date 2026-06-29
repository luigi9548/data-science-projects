import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df = pd.read_csv('airline_route_profitability.csv')

cols = [
    'Aircraft_Capacity', 'Passengers', 'Load_Factor', 'Flight_Hours',
    'Ticket_Revenue', 'Ancillary_Revenue', 'Total_Revenue',
    'Total_Cost', 'Profit', 'Profit_Margin'
]

rename = {
    'Aircraft_Capacity': 'Aircraft\nCapacity',
    'Passengers':        'Passengers',
    'Load_Factor':       'Load\nFactor',
    'Flight_Hours':      'Flight\nHours',
    'Ticket_Revenue':    'Ticket\nRevenue',
    'Ancillary_Revenue': 'Ancillary\nRevenue',
    'Total_Revenue':     'Total\nRevenue',
    'Total_Cost':        'Total\nCost',
    'Profit':            'Profit',
    'Profit_Margin':     'Profit\nMargin'
}

df_sel = df[cols].rename(columns=rename)

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Matrice di correlazione di Pearson
# ═════════════════════════════════════════════════════════════════════════════
pearson = df_sel.corr(method='pearson')
mask    = np.triu(np.ones_like(pearson, dtype=bool))

fig1, ax1 = plt.subplots(figsize=(11, 9))
sns.heatmap(pearson, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            vmin=-1, vmax=1, center=0, linewidths=0.5, linecolor='white',
            annot_kws={'size': 9}, cbar_kws={'label': 'Correlazione di Pearson'},
            ax=ax1)
ax1.set_title('Matrice di correlazione di Pearson', fontsize=13, fontweight='bold')
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('fig_pearson.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_pearson.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Matrice di correlazione di Spearman
# ═════════════════════════════════════════════════════════════════════════════
spearman = df_sel.corr(method='spearman')

fig2, ax2 = plt.subplots(figsize=(11, 9))
sns.heatmap(spearman, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            vmin=-1, vmax=1, center=0, linewidths=0.5, linecolor='white',
            annot_kws={'size': 9}, cbar_kws={'label': 'Correlazione di Spearman'},
            ax=ax2)
ax2.set_title('Matrice di correlazione di Spearman', fontsize=13, fontweight='bold')
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('fig_spearman.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_spearman.png")

# ═════════════════════════════════════════════════════════════════════════════
# Stampa valori correlazione con Profit e Profit_Margin per il testo
# ═════════════════════════════════════════════════════════════════════════════
print("\n--- Pearson: correlazioni con Profit ---")
print(pearson['Profit'].drop('Profit').sort_values(ascending=False).round(2))
print("\n--- Pearson: correlazioni con Profit_Margin ---")
print(pearson['Profit\nMargin'].drop('Profit\nMargin').sort_values(ascending=False).round(2))
print("\n--- Spearman: correlazioni con Profit ---")
print(spearman['Profit'].drop('Profit').sort_values(ascending=False).round(2))