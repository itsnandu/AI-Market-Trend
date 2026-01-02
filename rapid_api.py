import requests
import pandas as pd
from datetime import datetime

RAPIDAPI_KEY = "e88decae0bmsh13116115bc661b4p11a840jsnb89612413de3"
RAPIDAPI_HOST = "real-time-amazon-data.p.rapidapi.com"

ASIN = "B07ZPKN6YR"
COUNTRY = "US"

url = "https://rapidapi.com/letscrape-6bRBa3QguO5/api/real-time-amazon-data"

headers = {
    "x-rapidapi-key": RAPIDAPI_KEY,
    "x-rapidapi-host": RAPIDAPI_HOST,
}

params = {
    "asin": ASIN,
    "country": COUNTRY,
    "page": 1,
    "sort_by": "RECENT"
}

print("Requesting reviews...")

response = requests.get(url, headers=headers, params=params)

print("Status:", response.status_code)
print("Preview:", response.text[:200])  # debug

response.raise_for_status()
data = response.json()

reviews = data.get("data", {}).get("reviews", [])

rows = []
for r in reviews:
    rows.append({
        "asin": ASIN,
        "review_title": r.get("review_title"),
        "review_text": r.get("review_text"),
        "rating": r.get("rating"),
        "review_date": r.get("review_date"),
        "author": r.get("review_author"),
    })

df = pd.DataFrame(rows)
print("Reviews collected:", len(df))

df.to_csv("amazon_reviews.csv", index=False)
print("Saved amazon_reviews.csv")
