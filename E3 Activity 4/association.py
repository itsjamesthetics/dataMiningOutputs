'''
    Developed by: James Ald Y. Teves
    BS CS - IV
    Silliman University
    Date: January 16, 2026

    Instructor: Dr. Chester Cofino
    Association Rules: Making Sense of Data Mining Outputs
'''

#Import important libraries to be used in the project
import pandas as pd
import matplotlib.pyplot as plt

#Read the dataset
df = pd.read_csv("heart.csv")

#Check the headers and rows
print("Shape (rows, cols):", df.shape)
print(df.head())
print(df.isnull().sum())          # missing values check
print("Duplicates:", df.duplicated().sum())

#Prepare X and Y
X = df.drop(columns=["target"])
y = df["target"]

from mlxtend.frequent_patterns import apriori, association_rules

df_ar = df.copy()

bins = {
    "age": [0, 45, 55, 65, 120],
    "trestbps": [0, 120, 140, 200],
    "chol": [0, 200, 240, 300, 700],
    "thalach": [0, 140, 160, 180, 250],
    "oldpeak": [-1, 0.5, 1.5, 10]
}

for col, b in bins.items():
    df_ar[col] = pd.cut(df_ar[col], bins=b)

onehot = pd.get_dummies(df_ar.astype(str)).astype(bool)

freq_items = apriori(onehot, min_support=0.08, use_colnames=True)
rules = association_rules(freq_items, metric="lift", min_threshold=1.2)

top_rules = rules.sort_values("lift", ascending=False).head(10)
print(top_rules[["support", "confidence", "lift"]])

plt.barh(range(len(top_rules)), top_rules["lift"])
plt.yticks(range(len(top_rules)), [f"Rule {i+1}" for i in range(len(top_rules))])
plt.xlabel("Lift")
plt.title("Top Association Rules by Lift")
plt.gca().invert_yaxis()
plt.show()