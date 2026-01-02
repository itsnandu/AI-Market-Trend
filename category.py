from transformers import pipeline

# -----------------------------
# Zero-shot Classifier
# -----------------------------
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# -----------------------------
# Product Name
# -----------------------------

product_name = "MamaEarth Skin Illuminate Face Serum for Radiant Skin with Vitamin C & TurmericÂ Â (15 ml)"

# -----------------------------
# Possible Categories
# -----------------------------
# labels = [
#     "Electronics",
#     "Home Appliances",
#     "Kitchen Appliances",
#     "Fashion",
#     "Grocery",
#     "Furniture"
# ]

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
    "Fashion_Accessories"
]

# -----------------------------
# Predict Category
# -----------------------------
result = classifier(product_name, labels)

top_category = result["labels"][0]
top_score = result["scores"][0]


print("Predicted Category:", top_category)
print("Confidence Score:", round(top_score, 3))
