
# AIML Assignment 10
# PCA and K-Means Clustering on Wine Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Step 1: Load the Wine dataset

wine = load_wine()

X = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)

y = wine.target

print("FIRST FIVE RECORDS:")
print(X.head())

print("\nOriginal Dataset Shape:", X.shape)

print("\nWine Classes:")
print(wine.target_names)

# Step 2: Standardize the features

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeatures standardized successfully!")

# Step 3: Apply PCA to reduce dimensions to 2

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)

print("\nDATA AFTER PCA:")
print(pca_df.head())

print("\nReduced Dataset Shape:", X_pca.shape)

# Step 4: Display explained variance

explained_variance = pca.explained_variance_ratio_

print("\nEXPLAINED VARIANCE RATIO:")
print(explained_variance)

print("\nPC1 Variance:", round(explained_variance[0] * 100, 2), "%")
print("PC2 Variance:", round(explained_variance[1] * 100, 2), "%")

total_variance = sum(explained_variance)

print(
    "Total Explained Variance:",
    round(total_variance * 100, 2),
    "%"
)

# Step 5: Apply K-Means clustering on 2D PCA data

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_pca)

print("\nK-MEANS CLUSTERING COMPLETED!")
print("\nCluster Labels:")
print(clusters)

# Step 6: Visualize the K-Means clusters

plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=50
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Cluster Centers"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering on PCA Reduced Wine Dataset")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 7: Compare clusters with actual class labels

plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap="viridis",
    s=50
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Actual Wine Classes in PCA 2D Space")
plt.legend(
    handles=scatter.legend_elements()[0],
    labels=list(wine.target_names),
    title="Actual Classes"
)
plt.grid(True)
plt.tight_layout()
plt.show()

# Compare actual classes and predicted clusters

comparison = pd.crosstab(
    pd.Series(y, name="Actual Class"),
    pd.Series(clusters, name="K-Means Cluster")
)

print("\nACTUAL CLASSES VS K-MEANS CLUSTERS:")
print(comparison)

# Step 8: Calculate Silhouette Score

score = silhouette_score(X_pca, clusters)

print("\nSILHOUETTE SCORE:")
print(round(score, 4))

# Step 9: Analyze the results

print("\nRESULT ANALYSIS:")

print(
    "PCA reduced the original 13 features to 2 principal components."
)

print(
    f"The two components retained {total_variance * 100:.2f}% "
    "of the total variance."
)

print(
    f"The Silhouette Score is {score:.4f}."
)

if score > 0.5:
    print("The clustering shows good separation.")
elif score > 0.25:
    print("The clustering shows moderate separation.")
else:
    print("The clustering shows weak separation.")

print("\nASSIGNMENT COMPLETED SUCCESSFULLY!")
