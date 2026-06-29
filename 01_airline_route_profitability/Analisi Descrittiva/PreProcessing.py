import pandas as pd
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(current_dir, "airline_route_profitability.csv"))

print("Prime righe:")
print(df.head())

print("\nInfo dataset:")
df.info()

print("\nStatistiche:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistiche su Missing values:")
print(df[['Ancillary_Revenue','Catering_Cost','Handling_Cost']].describe())

print("\nDuplicati:")
print(df.duplicated().sum())

# Verifica coerenza matematica di valori derivati

#Calculated_Load
df['Calculated_Load'] = df['Passengers'] / df['Aircraft_Capacity']

"""
print("\nColonna creata correttamente:")
print(df[['Passengers','Aircraft_Capacity','Calculated_Load']].head())

df['Load_Diff'] = df['Load_Factor'] - df['Calculated_Load']

print("Differenza massima:", df['Load_Diff'].abs().max())
print("Media differenze:", df['Load_Diff'].abs().mean())

# Calculated_Revenue
df['Calculated_Revenue'] = df['Ticket_Revenue'] + df['Ancillary_Revenue']

df['Revenue_Diff'] = df['Total_Revenue'] - df['Calculated_Revenue']

print("Max revenue diff:", df['Revenue_Diff'].abs().max())

# Calculated_Profit
df['Calculated_Profit'] = df['Total_Revenue'] - df['Total_Cost']

df['Profit_Diff'] = df['Profit'] - df['Calculated_Profit']

print("Max profit diff:", df['Profit_Diff'].abs().max())
"""
# Imputazione a 0 dei valori mancanti 
cols_to_fill = ['Ancillary_Revenue', 'Catering_Cost', 'Handling_Cost']
df[cols_to_fill] = df[cols_to_fill].fillna(0)

print(df.isnull().sum())

df.to_csv("airplane_dataset_imputato.csv", index=False)