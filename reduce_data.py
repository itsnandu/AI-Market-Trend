import pandas as pd

df = pd.read_csv("combined_cleaned_data.csv")

KEEP_RATIO = 0.3

df_reduced = (
    df.groupby(['product', 'rating'], group_keys=False)
    .apply(lambda x: x.sample(n=max(1, int(len(x) * KEEP_RATIO)), random_state=42))
    .reset_index(drop=True)  # Clean index
)

print("Original rows:", len(df))
print("Reduced rows:", len(df_reduced))

df_reduced.to_csv("flipkart_product_reduced.csv", index=False, encoding="utf-8")
