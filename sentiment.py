import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("combined_cleaned_data.csv")

# -----------------------------
# VADER Sentiment Setup
# -----------------------------
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

# -----------------------------
# Sentiment Score Calculation
# -----------------------------
df['sentiment_score_vader'] = df['cleaned_text'].apply(
    lambda x: sia.polarity_scores(str(x))['compound']
)

# -----------------------------
# Label Function
# -----------------------------
def label(score):
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    else:
        return "neutral"

df['sentiment_vader'] = df['sentiment_score_vader'].apply(label)

# -----------------------------
# Save Output
# -----------------------------
df.to_csv("output_vader_sentiment.csv", index=False)

print("VADER sentiment analysis completed. Saved as output_vader_sentiment.csv")
