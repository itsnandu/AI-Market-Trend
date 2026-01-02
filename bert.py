import pandas as pd
from transformers import pipeline

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("combined_cleaned_data.csv").head(5)

# -----------------------------
# Load BERT Sentiment Model
# -----------------------------
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

# -----------------------------
# Apply Sentiment Analysis
# -----------------------------
def get_sentiment(text):
    if pd.isna(text) or text.strip() == "":
        return "Neutral"
    result = sentiment_pipeline(text[:512])  # BERT max token limit
    print(result[0])
    return result[0]["label"]

df["sentiment"] = df["review_text"].apply(get_sentiment)

# -----------------------------
# Save Output
# -----------------------------
df.to_csv("bert_sentiment_output.csv", index=False)

print("Sentiment analysis completed.")

