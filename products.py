import pandas as pd
from transformers import pipeline
import torch
import re

# -----------------------------
# Load CSV
# -----------------------------
df = pd.read_csv("flipkart_product_reduced.csv").head(100)  # remove head() later

# -----------------------------
# Clean product name function
# -----------------------------
def clean_product_name(text):
    text = str(text).lower()
    text = re.sub(r"\d+", " ", text)              # remove numbers
    text = re.sub(r"[^a-zA-Z\s]", " ", text)      # remove special chars
    text = re.sub(r"\s+", " ", text).strip()      # remove extra spaces
    return text

df["clean_product"] = df["product"].apply(clean_product_name)

# -----------------------------
# Split Flipkart / non-Flipkart
# -----------------------------
df_flipkart = df[df["source"].str.lower() == "flipkart"].copy()
df_non_flipkart = df[df["source"].str.lower() != "flipkart"].copy()

# -----------------------------
# Zero-shot classifier (GPU if available)
# -----------------------------
device = 0 if torch.cuda.is_available() else -1
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=device,
)

labels = [
    "Electricals_Power_Backup",
    "Home_Appliances",
    "Kitchen_Appliances",
    "Furniture",
    "Home_Storage_Organization",
    "Computers_Tablets",
    "Mobile_Accessories",
    "Wearables",
    "TV_Audio_Entertainment",
    "Networking_Devices",
    "Toys_Kids",
    "Gardening_Outdoor",
    "Kitchen_Dining",
    "Mens_Clothing",
    "Footwear",
    "Beauty_Personal_Care",
    "Security_Surveillance",
    "Office_Printer_Supplies",
    "Software",
    "Fashion_Accessories",
]

# -----------------------------
# Deduplicate Flipkart products (use cleaned name)
# -----------------------------
unique_products = (
    df_flipkart[["product", "clean_product"]]
    .dropna()
    .drop_duplicates(subset="clean_product")
    .to_dict("records")
)

# -----------------------------
# Rule-based keyword override
# -----------------------------
def keyword_override(clean_name):
    if "juicer" in clean_name or "mixer" in clean_name or "grinder" in clean_name:
        return "Kitchen_Appliances"
    if "charger" in clean_name or "cable" in clean_name or "cover" in clean_name:
        return "Mobile_Accessories"
    if "toy" in clean_name or "kids" in clean_name:
        return "Toys_Kids"
    return None

# -----------------------------
# Batch classify
# -----------------------------
batch_size = 16
pred_rows = []

for i in range(0, len(unique_products), batch_size):
    batch = unique_products[i : i + batch_size]
    texts = [item["clean_product"] for item in batch]

    results = classifier(texts, labels)

    if isinstance(results, dict):
        results = [results]

    for item, res in zip(batch, results):
        override_category = keyword_override(item["clean_product"])

        final_category = (
            override_category if override_category else res["labels"][0]
        )

        final_confidence = (
            1.0 if override_category else round(float(res["scores"][0]), 3)
        )

        pred_rows.append(
            {
                "product": item["product"],
                "predicted_category": final_category,
                "category_confidence": final_confidence,
            }
        )

pred_df = pd.DataFrame(pred_rows)

# -----------------------------
# Merge predictions back
# -----------------------------
df_flipkart = df_flipkart.merge(
    pred_df,
    on="product",
    how="left",
)

# -----------------------------
# Non-Flipkart rows
# -----------------------------
df_non_flipkart["predicted_category"] = None
df_non_flipkart["category_confidence"] = None

# -----------------------------
# Combine & Save
# -----------------------------
df_final = pd.concat([df_flipkart, df_non_flipkart], ignore_index=True)

df_final.to_csv("all_category_predictions.csv", index=False)

print("✅ Category prediction completed with cleaning + rule-based fixes.")
