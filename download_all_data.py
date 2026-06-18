import pandas as pd
import requests
import json
from io import StringIO

monthly_df = pd.read_csv("bangkok_monthly.csv", index_col=False)

dfs = []
for _, row in monthly_df.iterrows():
    url = row['URL']
    print(f"Fetching data from: {url}...")

    response = requests.get(url)
    if response.status_code == 200:
        data = StringIO(response.text)
        
        df = pd.read_csv(data)
        dfs.append(df)

combined_df = pd.concat(dfs, ignore_index=True)
combined_df.to_csv("bangkok_combined.csv", index=False)