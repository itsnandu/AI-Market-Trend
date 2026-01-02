import nltk
from nltk.corpus import stopwords

# --------------------------
# 1. Download NLTK Stopwords
# --------------------------
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

print(stop_words)
