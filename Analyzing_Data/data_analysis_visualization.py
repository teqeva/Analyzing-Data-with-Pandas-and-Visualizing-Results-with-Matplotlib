# data_analysis_visualization.py
"""
Data Analysis and Visualization with Pandas & Matplotlib
Using the Iris Dataset

Objective:
- Load and explore the dataset
- Perform basic statistical analysis
- Create visualizations (line, bar, histogram, scatter, pairplot)
- Document findings
"""

# -----------------------------
# Step 0: Import Libraries
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

sns.set(style="whitegrid")  # nicer plot aesthetics

# -----------------------------
# Step 1: Load and Explore Dataset
# -----------------------------
# Load CSV
df = pd.read_csv('iris.csv')

# Display first 5 rows
print("First 5 rows of the dataset:\n", df.head())

# Dataset info
print("\nDataset info:")
print(df.info())

# Check missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Clean missing values (if any)
df = df.fillna(df.mean())

# -----------------------------
# Step 2: Basic Data Analysis
# -----------------------------
# Summary statistics
print("\nBasic statistics:")
print(df.describe())

# Group by categorical column 'species' and compute mean
grouped = df.groupby('species').mean()
print("\nAverage values per species:")
print(grouped)

print("\nObservation: Average petal and sepal measurements differ between species.\n")

# -----------------------------
# Step 3: Visualizations
# -----------------------------
# 1️⃣ Line Chart: Sepal Length Trend
plt.figure(figsize=(8,4))
plt.plot(df['sepal_length'], label='Sepal Length', color='blue')
plt.title('Sepal Length Trend')
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.show()

# 2️⃣ Bar Chart: Average Petal Length per Species
avg_petal = df.groupby('species')['petal_length'].mean()
plt.figure(figsize=(6,4))
avg_petal.plot(kind='bar', color='orange', title='Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.show()

# 3️⃣ Histogram: Sepal Width Distribution
plt.figure(figsize=(6,4))
plt.hist(df['sepal_width'], bins=10, color='green', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# 4️⃣ Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(6,4))
plt.scatter(df['sepal_length'], df['petal_length'], c='purple', alpha=0.6)
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.show()

# 5️⃣ Pairplot using seaborn
sns.pairplot(df, hue='species')
plt.show()

# -----------------------------
# Step 4: Observations / Findings
# -----------------------------
print("✅ Observations:")
print("- Petal lengths and widths differ noticeably between species.")
print("- Setosa has smaller petals compared to Versicolor and Virginica.")
print("- Scatter plots reveal clear separation between species based on petal and sepal dimensions.")
print("- Histograms help understand the distribution of each numerical feature.")
print("- Line plots can show trends or identify anomalies across samples.")

