import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np

df = pd.read_csv('airplane_dataset_imputato.csv')

# ── Palette coerente ──────────────────────────────────────────────────────────
COLOR_TICKET    = '#2196F3'
COLOR_ANCILLARY = '#90CAF9'
COST_PALETTE    = sns.color_palette('Blues_r', 14)

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Composizione media dei ricavi (Ticket vs Ancillary)
# ═════════════════════════════════════════════════════════════════════════════
ticket_mean    = df['Ticket_Revenue'].mean()
ancillary_mean = df['Ancillary_Revenue'].mean()
total_rev_mean = ticket_mean + ancillary_mean

labels  = ['Ticket Revenue', 'Ancillary Revenue']
values  = [ticket_mean, ancillary_mean]
colors  = [COLOR_TICKET, COLOR_ANCILLARY]
explode = (0.03, 0.03)

fig1, axes1 = plt.subplots(1, 2, figsize=(12, 5))
fig1.suptitle('Composizione media dei Ricavi per volo', fontsize=14, fontweight='bold', y=1.01)

# --- Torta ---
ax_pie = axes1[0]
wedges, texts, autotexts = ax_pie.pie(
    values, labels=labels, colors=colors, explode=explode,
    autopct='%1.1f%%', startangle=90,
    textprops={'fontsize': 11},
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
)
for at in autotexts:
    at.set_fontsize(12)
    at.set_fontweight('bold')
ax_pie.set_title('Proporzione tra le fonti di ricavo', fontsize=12)

# --- Barre con valori assoluti ---
ax_bar = axes1[1]
bars = ax_bar.bar(labels, values, color=colors, edgecolor='white', width=0.5)
ax_bar.set_title('Valore medio per volo (€)', fontsize=12)
ax_bar.set_ylabel('Ricavo medio (€)')
ax_bar.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))
ax_bar.set_ylim(0, max(values) * 1.2)
for bar, val in zip(bars, values):
    ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
                f'€ {val:,.0f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax_bar.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('fig_ricavi.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_ricavi.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Composizione media dei costi (barre orizzontali ordinate)
# ═════════════════════════════════════════════════════════════════════════════
cost_cols = [
    'Fuel_Cost', 'Sales_Distribution_Cost', 'Overhead_Cost',
    'Depreciation_Cost', 'Maintenance_Cost', 'Marketing_Cost',
    'Crew_Cost', 'Catering_Cost', 'Passenger_Service_Cost',
    'Airport_Fees', 'Insurance_Cost', 'Handling_Cost',
    'Navigation_Fees', 'IT_Systems_Cost'
]

labels_cost = [c.replace('_Cost', '').replace('_', ' ') for c in cost_cols]
# Rinomina manuale per leggibilità
rename_map = {
    'Sales Distribution': 'Sales & Distribution',
    'Passenger Service' : 'Passenger Service',
    'IT Systems'        : 'IT Systems',
}
labels_cost = [rename_map.get(l, l) for l in labels_cost]

means_cost = df[cost_cols].mean().values
total_cost = means_cost.sum()

# Ordina per valore decrescente
order      = np.argsort(means_cost)[::-1]
means_sort = means_cost[order]
labels_sort = [labels_cost[i] for i in order]
pct_sort   = means_sort / total_cost * 100

fig2, ax2 = plt.subplots(figsize=(11, 7))
bars2 = ax2.barh(labels_sort[::-1], means_sort[::-1],
                 color=sns.color_palette('Blues_r', len(means_sort)),
                 edgecolor='white')

ax2.set_title('Composizione media dei Costi per volo', fontsize=14, fontweight='bold')
ax2.set_xlabel('Costo medio (€)')
ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))
ax2.spines[['top', 'right']].set_visible(False)

# Etichette valore + percentuale
for bar, val, pct in zip(bars2, means_sort[::-1], pct_sort[::-1]):
    ax2.text(val + 300, bar.get_y() + bar.get_height()/2,
             f'€ {val:,.0f}  ({pct:.1f}%)',
             va='center', fontsize=9)

ax2.set_xlim(0, means_sort.max() * 1.45)
plt.tight_layout()
plt.savefig('fig_costi.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_costi.png")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURA 3 – Rapporto Revenue / Cost (efficienza per volo)
# ═════════════════════════════════════════════════════════════════════════════
df['Rev_Cost_Ratio'] = df['Total_Revenue'] / df['Total_Cost']

fig3, ax3 = plt.subplots(figsize=(10, 5))
sns.histplot(df['Rev_Cost_Ratio'], bins=50, kde=True,
             color=COLOR_TICKET, edgecolor='white', ax=ax3)
ax3.axvline(1, color='red', linestyle='--', linewidth=1.5, label='Break-even (ratio = 1)')
ax3.axvline(df['Rev_Cost_Ratio'].median(), color='green', linestyle='-',
            linewidth=1.5, label=f"Mediana = {df['Rev_Cost_Ratio'].median():.2f}")
ax3.set_title('Distribuzione del rapporto Revenue / Cost per volo', fontsize=13, fontweight='bold')
ax3.set_xlabel('Revenue / Cost Ratio')
ax3.set_ylabel('Frequenza')
ax3.legend()
ax3.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('fig_ratio.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvato: fig_ratio.png")