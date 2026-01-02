import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# --------------------------
# 1. Download NLTK Stopwords
# --------------------------
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

print(stop_words)
# --------------------------
# 2. Load CSV (Encoding Safe)
# --------------------------
df = pd.read_csv("flipkart_product.csv", encoding="latin1", engine="python")

# --------------------------
# 3. Drop exact duplicate rows
# --------------------------
df = df.drop_duplicates()

# --------------------------
# 4. Lowercase all text columns
# --------------------------
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].astype(str).str.lower()

# --------------------------
# 5. Remove punctuation
# --------------------------
def remove_punctuation(text):
    if isinstance(text, str):
        return re.sub(r"[^\w\s]", "", text)
    return text

for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(remove_punctuation)

# --------------------------
# 6. Remove stopwords (NLTK)
# --------------------------
def remove_stopwords(text):
    if isinstance(text, str):
        return " ".join(
            [word for word in text.split() if word not in stop_words]
        )
    return text

for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(remove_stopwords)

# --------------------------
# 7. Remove extra spaces
# --------------------------
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].str.replace(r"\s+", " ", regex=True).str.strip()

# --------------------------
# 8. Save Cleaned Output
# --------------------------
df.to_csv("flipkart_product_cleaned.csv", index=False)

print("✅ Data Cleaning Completed Successfully!")
