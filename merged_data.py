import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# --------------------------
# 1. Download stopwords
# --------------------------
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# --------------------------
# CLEANING FUNCTIONS
# --------------------------
def clean_lowercase(text):
    if isinstance(text, str):
        return text.lower()
    return text

def clean_punctuation(text):
    if isinstance(text, str):
        return re.sub(r"[^\w\s]", "", text)
    return text

def clean_stopwords(text):
    if isinstance(text, str):
        return " ".join([w for w in text.split() if w not in stop_words])
    return text

def clean_whitespace(text):
    if isinstance(text, str):
        return re.sub(r"\s+", " ", text).strip()
    return text

def clean_text(text):
    text = clean_lowercase(text)
    text = clean_punctuation(text)
    text = clean_stopwords(text)
    text = clean_whitespace(text)
    return text

# --------------------------
# 2. LOAD FILES
# --------------------------
df_flip = pd.read_csv("flipkart_product.csv", encoding="latin1", engine="python")

df_amazon = pd.read_excel("Amazon DataSheet - Pradeep.xlsx")

def clean_text_flip(t):
    t = str(t)
        # 1. Remove non-ASCII garbled characters
    t = re.sub(r"[^\x00-\x7F]", " ", t)

    # 2. Remove ALL special characters except letters/numbers/space
    t = re.sub(r"[^a-zA-Z0-9 ]", " ", t)

    # 3. Collapse multiple spaces into one
    t = re.sub(r"\s+", " ", t)

    return t.strip()

df_flip = df_flip.applymap(lambda x: clean_text_flip(x) if isinstance(x, str) else x)

# --------------------------
# 3. STANDARDIZE FLIPKART COLUMNS
# --------------------------
df_flip = df_flip.rename(columns={
    "ProductName": "product",
    "Review": "review_title",
    "Summary": "review_text",
    "Rate": "rating"
})

df_flip["source"] = "flipkart"
df_flip["review_date"] = ""         # Flipkart has no date
df_flip["sentiment_label"] = ""     # Flipkart has no sentiment
df_flip["category"]=""

# --------------------------
# 4. STANDARDIZE AMAZON COLUMNS
# --------------------------
df_amazon = df_amazon.rename(columns={
    "Product Name": "product",
    "Comment": "review_text",
    "Star Rating": "rating",
    "Date of Review": "review_date",
    "Category":"category",
    "Sentiment": "sentiment_label"   # <-- IMPORTANT UPDATE
})

df_amazon["source"] = "amazon"
df_amazon["review_title"] = ""      # Amazon has no title

# --------------------------
# 5. KEEP ONLY REQUIRED COLUMNS
# --------------------------
required = [
    "source",
    "product",
    "review_text",
    "review_title",
    "rating",
    "category",
    "review_date",
    "sentiment_label"
]

df_flip = df_flip[required]
df_amazon = df_amazon[required]

# --------------------------
# 6. COMBINE BOTH
# --------------------------
df = pd.concat([df_flip, df_amazon], ignore_index=True)

# --------------------------
# 7. CLEAN review_text
# --------------------------
df["cleaned_text"] = df["review_text"].astype(str).apply(clean_text)

# clean product name 
df['product']=df["product"].astype(str).apply(clean_text)
# --------------------------
# 8. ADD sentiment_score placeholder
# --------------------------
df["sentiment_score"] = ""

# --------------------------
# 9. SAVE OUTPUT
# --------------------------
df.to_csv("combined_cleaned_data.csv", index=False)
print("✅ Final dataset saved as combined_cleaned_data.csv (Amazon sentiment included!)")