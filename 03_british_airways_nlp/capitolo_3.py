import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Carica il dataset (assicurati che abbia la colonna 'CleanedText' generata in precedenza)
df = pd.read_csv('data/BA_AirlineReviews_Cleaned.csv')

# Funzione di supporto per evitare testi vuoti
def get_text(series):
    return " ".join(str(review) for review in series if pd.notnull(review))

# 1. WORDCLOUD GENERALE
text_all = get_text(df['CleanedText'])
wc_all = WordCloud(width=800, height=500, background_color='white', colormap='viridis').generate(text_all)

plt.figure(figsize=(10, 6))
plt.imshow(wc_all, interpolation='bilinear')
plt.axis("off")
plt.title("WordCloud - Generale", fontsize=16)
plt.tight_layout()
plt.savefig('wordcloud_generale.png')
plt.close()

# 2. WORDCLOUD PER SENTIMENT (Recommended)
text_pos = get_text(df[df['Recommended'] == 'yes']['CleanedText'])
text_neg = get_text(df[df['Recommended'] == 'no']['CleanedText'])

fig, ax = plt.subplots(1, 2, figsize=(16, 6))
wc_pos = WordCloud(width=800, height=800, background_color='white', colormap='Greens').generate(text_pos)
wc_neg = WordCloud(width=800, height=800, background_color='white', colormap='Reds').generate(text_neg)

ax[0].imshow(wc_pos, interpolation='bilinear')
ax[0].axis("off")
ax[0].set_title("Recensioni Positive (Recommended: Yes)", fontsize=16)

ax[1].imshow(wc_neg, interpolation='bilinear')
ax[1].axis("off")
ax[1].set_title("Recensioni Negative (Recommended: No)", fontsize=16)

plt.tight_layout()
plt.savefig('wordclouds_sentiment.png')
plt.close()

# 3. WORDCLOUD PER CLASSE (Economy vs Business)
text_eco = get_text(df[df['SeatType'] == 'Economy Class']['CleanedText'])
text_bus = get_text(df[df['SeatType'] == 'Business Class']['CleanedText'])

fig, ax = plt.subplots(1, 2, figsize=(16, 6))
wc_eco = WordCloud(width=800, height=800, background_color='white', colormap='Blues').generate(text_eco)
wc_bus = WordCloud(width=800, height=800, background_color='white', colormap='Purples').generate(text_bus)

ax[0].imshow(wc_eco, interpolation='bilinear')
ax[0].axis("off")
ax[0].set_title("Economy Class", fontsize=16)

ax[1].imshow(wc_bus, interpolation='bilinear')
ax[1].axis("off")
ax[1].set_title("Business Class", fontsize=16)

plt.tight_layout()
plt.savefig('wordclouds_class.png')
plt.close()

print("Immagini generate con successo!")