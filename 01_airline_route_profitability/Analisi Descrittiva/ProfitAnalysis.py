import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.ticker import FuncFormatter
import seaborn as sns

df = pd.read_csv("airplane_dataset_imputato.csv")

# Calcolo del profitto
df['ProfitCalculated'] = df['Total_Revenue'] - df['Total_Cost']

# Controllo le prime righe
print(df[['Total_Revenue', 'Total_Cost', 'Profit', 'ProfitCalculated']].head())


# Calcolo di media mediana e Deviazione standard
mean_profit = df['Profit'].mean()
median_profit = df['Profit'].median()
std_profit = df['Profit'].std()

print(f"Media: {mean_profit:.2f}")
print(f"Mediana: {median_profit:.2f}")
print(f"Deviazione standard: {std_profit:.2f}")

voli_in_perdita = df[df['Profit_Margin'] < 0]

# Vedere tutte le righe e la colonna Profit_Margin
#with pd.option_context('display.max_rows', None):
 #   print(voli_in_perdita[['Profit_Margin']])


# Istogramma con linee di media e mediana
plt.figure(figsize=(10,6))
sns.histplot(df['Profit'], bins=30, color='skyblue', kde=True)

# Linee di media e mediana
plt.axvline(mean_profit, color='red', linestyle='--', label=f'Media')
plt.axvline(median_profit, color='green', linestyle='-', label=f'Mediana')

plt.title('Distribuzione dei profitti con Media e Mediana')
plt.xlabel('Profit')
plt.ylabel('Frequenza')
plt.legend()
plt.show()


# Profit Margin = Profit / Total Revenue
df['Profit_MarginCal'] = df['Profit'] / df['Total_Revenue']
print((df['Profit_MarginCal'] - df['Profit_MarginCal']).abs().describe())

print("Mediana Profit:", df['Profit'].median())
print("Mediana Profit Margin:", df['Profit_Margin'].median())
print("Mediana Revenue:", df['Total_Revenue'].median())
print("Media Revenue:", df['Total_Revenue'].mean())

# Distribuzione dei ricavi
df['Total_Revenue'].hist(bins=50)
plt.title('Distribuzione Revenue')
plt.show()

# Controllo
print(df[['Total_Revenue', 'Profit', 'Profit_Margin', 'Profit_MarginCal']].head())

# Funzione per aggiungere il simbolo %
formatter = FuncFormatter(lambda x, pos: f'{x:.0f}%')

plt.figure(figsize=(10,6))
sns.histplot(df['Profit_Margin'], bins=45, color='skyblue', kde=True)
plt.title('Distribuzione del Profit Margin dei voli')
plt.xlabel('Profit Margin')
plt.ylabel('Frequenza')

# Linee per 0% e 20% margine
plt.axvline(0, color='red', linestyle='--', label='Voli in perdita')
plt.axvline(20, color='green', linestyle='--', label='Alto margine >20%')

# Formattazione percentuale sull'asse X
plt.gca().xaxis.set_major_formatter(formatter)
plt.legend()
plt.show()