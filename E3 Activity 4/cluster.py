'''
    Developed by: James Ald Y. Teves
    BS CS - IV
    Silliman University
    Date: January 16, 2026

    Instructor: Dr. Chester Cofino
    Clustering: Making Sense of Data Mining Outputs
'''

#Import important libraries to be used in the project
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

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



scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

k_values = range(2, 6)
sil_scores = []

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil_scores.append(silhouette_score(X_scaled, labels))

plt.plot(k_values, sil_scores, marker='o')
plt.title("Silhouette Score vs Number of Clusters")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.show()


# Final clustering with k = 2
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Reduce dimensions for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters)
plt.title("K-Means Clustering Visualization (PCA)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()