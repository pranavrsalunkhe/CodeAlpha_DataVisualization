import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


current_dir = os.path.dirname(__file__)
csv_path = os.path.join(current_dir, "titanic.csv")
df = pd.read_csv(csv_path)


output_dir = os.path.join(current_dir, "graphs")
os.makedirs(output_dir, exist_ok=True)

sns.set_style("whitegrid")


plt.figure(figsize=(6,4))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.savefig(os.path.join(output_dir, "survival_by_gender.png"))
plt.close()


plt.figure(figsize=(6,4))
sns.countplot(data=df, x="Pclass")
plt.title("Passenger Class Distribution")
plt.savefig(os.path.join(output_dir, "passenger_class.png"))
plt.close()


plt.figure(figsize=(8,5))
sns.histplot(df["Age"].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig(os.path.join(output_dir, "age_distribution.png"))
plt.close()


plt.figure(figsize=(8,5))
sns.boxplot(y=df["Fare"])
plt.title("Fare Distribution")
plt.savefig(os.path.join(output_dir, "fare_boxplot.png"))
plt.close()

plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig(os.path.join(output_dir, "heatmap.png"))
plt.close()

print("All visualizations created successfully!")