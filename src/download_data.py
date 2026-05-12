import pandas as pd

url = "https://raw.githubusercontent.com/LuisM78/Occupancy-detection-data/master/datatraining.txt"
df = pd.read_csv(url, parse_dates=['date'])
print(f"Downloaded {df.shape[0]} rows")
df.to_csv("data/raw_telemetry.csv", index=False)
print("Saved to data/raw_telemetry.csv")