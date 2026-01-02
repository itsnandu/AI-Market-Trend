import requests
import pandas as pd
from datetime import datetime
import time

# -----------------------------
# Labels (Categories)
# -----------------------------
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
# Reddit API
# -----------------------------
url = "https://www.reddit.com/search.json"
headers = {
    "User-Agent": "Mozilla/5.0 (ConsumerTrendAnalysisBot)"
}

all_rows = []

# -----------------------------
# Loop through labels
# -----------------------------
for label in labels:
    print(f"Fetching data for: {label}")

    params = {
        "q": label.replace("_", " "),
        "limit": 100
    }

    response = requests.get(url, headers=headers, params=params)

    if response.status_code != 200:
        print(f"Failed for {label}")
        continue

    data = response.json()

    for post in data["data"]["children"]:
        post_data = post["data"]
        all_rows.append({
            "source": "Reddit",
            "category_label": label,
            "query": label.replace("_", " "),
            "title": post_data.get("title", ""),
            "selftext": post_data.get("selftext", ""),
            "subreddit": post_data.get("subreddit", ""),
            "score": post_data.get("score", 0),
            "num_comments": post_data.get("num_comments", 0),
            "created_date": datetime.utcfromtimestamp(
                post_data.get("created_utc", 0)
            )
        })

    # polite delay (avoid rate-limit)
    time.sleep(2)

# -----------------------------
# Create DataFrame
# -----------------------------
df = pd.DataFrame(all_rows)

# Remove empty text rows
df = df[df["selftext"].str.strip() != ""].reset_index(drop=True)

print("Total records collected:", len(df))
print(df.head())

# -----------------------------
# Save to Excel
# -----------------------------
output_file = "reddit_mixed_consumer_data.csv"
df.to_csv(output_file, index=False)

print(f"Mixed dataset saved to: {output_file}")
