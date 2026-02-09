import pandas as pd
import re

# Try to read test.csv as Excel or CSV
try:
    df = pd.read_excel('test.csv')
    print("Loaded from Excel")
except:
    df = pd.read_csv('test.csv')
    print("Loaded from CSV")

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst few rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
