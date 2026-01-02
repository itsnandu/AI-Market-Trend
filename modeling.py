from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# -----------------------------
# Sample documents
# -----------------------------
documents = [
    "battery backup inverter power",
    "power inverter battery charging",
    "washing machine home appliance",
    "refrigerator cooling appliance",
    "mobile phone charger cable",
    "smartphone battery charging"
]

# -----------------------------
# Convert text to numbers
# -----------------------------
vectorizer = CountVectorizer(stop_words="english")
doc_term_matrix = vectorizer.fit_transform(documents)

# -----------------------------
# LDA Model
# -----------------------------
lda = LatentDirichletAllocation(
    n_components=2,   # number of topics
    random_state=42
)

lda.fit(doc_term_matrix)

# -----------------------------
# Show topics
# -----------------------------
words = vectorizer.get_feature_names_out()

for topic_id, topic in enumerate(lda.components_):
    top_words = [words[i] for i in topic.argsort()[-5:]]
    print(f"Topic {topic_id}: {top_words}")

