import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

print("IMPORT LIBRARIES")

df = pd.read_csv(r"C:/Users/Hello/OneDrive/Desktop/File/shopping_trends.csv")

print("LOAD DATA")
print(df.shape)
print("First 5 rows:\n", df.head())

print("\nInfo:\n")
df.info()

print("\nDATA CLEANING")

print("\nMissing Values:\n", df.isnull().sum())

df.dropna(inplace=True)

df.rename(columns={'Purchase Amount (USD)': 'Amount'}, inplace=True)

print("\nColumns:\n", df.columns)
print("\nSummary:\n", df.describe())

print("\nNUMPY")

amount_array = np.array(df['Amount'])
print("Max:", np.max(amount_array))
print("Min:", np.min(amount_array))
print("Mean:", np.mean(amount_array))

print("\nCOUNT PLOT")

ax = sns.countplot(data=df, x='Category', hue='Gender')

for container in ax.containers:
    ax.bar_label(container)

plt.title("Count by Category and Gender")
plt.xticks(rotation=45)
plt.show()

print("\nSALES BY CATEGORY")

sales_category = df.groupby('Category', as_index=False)['Amount'].sum().sort_values(by='Amount', ascending=False)

ax = sns.barplot(data=sales_category, x='Category', y='Amount')

for container in ax.containers:
    ax.bar_label(container, fmt='%.0f')

plt.title("Total Sales by Category")
plt.xticks(rotation=45)
plt.show()

print("\nTOP LOCATIONS")

top_locations = df.groupby('Location', as_index=False)['Amount'].sum().sort_values(by='Amount', ascending=False).head(10)

ax = sns.barplot(data=top_locations, x='Location', y='Amount')

for container in ax.containers:
    ax.bar_label(container, fmt='%.0f')

plt.title("Top 10 Locations by Sales")
plt.xticks(rotation=45)
plt.show()

print("\nGENDER VS SALES")

gender_sales = df.groupby('Gender', as_index=False)['Amount'].sum()

ax = sns.barplot(data=gender_sales, x='Gender', y='Amount')

for container in ax.containers:
    ax.bar_label(container, fmt='%.0f')

plt.title("Total Sales by Gender")
plt.show()

print("\nHISTOGRAM")

plt.hist(df['Amount'], bins=30, edgecolor='black')
plt.title("Distribution of Purchase Amount")
plt.xlabel("Amount")
plt.ylabel("Frequency")
plt.show()

print("\nPIE CHART")

gender_sales = df.groupby('Gender')['Amount'].sum()

gender_sales.plot(kind='pie', autopct='%1.1f%%')
plt.title("Sales Contribution by Gender")
plt.ylabel("")
plt.show()

print("\nSCATTER PLOT")

sample_df = df.sample(300)

plt.scatter(sample_df['Previous Purchases'], sample_df['Amount'])
plt.title("Previous Purchases vs Amount")
plt.xlabel("Previous Purchases")
plt.ylabel("Amount")
plt.show()

print("\nHEATMAP")

corr = df.select_dtypes(include=['int64', 'float64']).corr()

plt.figure(figsize=(8,5))
sns.heatmap(corr, annot=True, fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()

print("\nLINE PLOT")

plt.plot(df['Amount'].values)
plt.title("Sales Trend")
plt.xlabel("Index")
plt.ylabel("Amount")
plt.show()

print("\nBOXPLOT")

sns.boxplot(x=df['Amount'])
plt.title("Outlier Detection")
plt.show()

print("\nPROJECT COMPLETED")
