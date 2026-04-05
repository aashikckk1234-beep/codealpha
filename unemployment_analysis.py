# ==============================
# Unemployment Analysis Project
# ==============================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Style
sns.set(style="whitegrid")

# 2. Load Dataset
df = pd.read_csv("unemployment.csv")

# 3. Data Cleaning
# ------------------

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# Convert date column (change 'date' if your column name is different)
df['date'] = pd.to_datetime(df['date'])

# Sort by date
df = df.sort_values(by='date')

# Remove duplicates
df = df.drop_duplicates()

# Handle missing values
df = df.dropna()

# Display basic info
print("\nDataset Info:\n")
print(df.info())

print("\nFirst 5 Rows:\n")
print(df.head())

# 4. Feature Engineering
# ----------------------

df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

# 5. Exploratory Data Analysis (EDA)
# ----------------------------------

print("\nSummary Statistics:\n")
print(df.describe())

# 6. Visualization: Unemployment Trend
# ------------------------------------

plt.figure(figsize=(12,6))
sns.lineplot(data=df, x='date', y='unemployment_rate')
plt.title("Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 7. COVID-19 Impact Analysis
# ---------------------------

before_covid = df[df['date'] < '2020-01-01']
after_covid = df[df['date'] >= '2020-01-01']

# Plot comparison
plt.figure(figsize=(12,6))
sns.lineplot(data=before_covid, x='date', y='unemployment_rate', label='Before COVID')
sns.lineplot(data=after_covid, x='date', y='unemployment_rate', label='After COVID', color='red')
plt.title("Impact of COVID-19 on Unemployment Rate")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Average comparison
print("\nAverage Unemployment Rate:")
print("Before COVID:", before_covid['unemployment_rate'].mean())
print("After COVID:", after_covid['unemployment_rate'].mean())

# 8. Seasonal Analysis
# --------------------

monthly_avg = df.groupby('month')['unemployment_rate'].mean()

plt.figure(figsize=(10,5))
monthly_avg.plot(kind='bar', color='skyblue')
plt.title("Average Monthly Unemployment Rate")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 9. Yearly Trend
# ----------------

yearly_avg = df.groupby('year')['unemployment_rate'].mean()

plt.figure(figsize=(10,5))
yearly_avg.plot(marker='o')
plt.title("Yearly Average Unemployment Rate")
plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.grid()
plt.tight_layout()
plt.show()

# 10. Save Cleaned Data
# ---------------------

df.to_csv("cleaned_unemployment.csv", index=False)

print("\n✅ Analysis Complete. Cleaned dataset saved as 'cleaned_unemployment.csv'")
