
# AIML Assignment 10 - PCA and K-Means Clustering on Wine Dataset

## Aim

Use the Wine dataset or IRIS dataset. Apply PCA to reduce features to 2D, then visualize clustering using K-Means. Analyze how well PCA preserved cluster separation.

## Problem Statement

Use the Wine dataset or IRIS dataset. Apply PCA to reduce features to 2D, then visualize clustering using K-Means. Analyze how well PCA preserved cluster separation.

## Theory

### 1. Principal Component Analysis (PCA)

PCA is a dimensionality reduction technique that transforms high-dimensional data into fewer dimensions while retaining as much variance (information) as possible.

- It finds new orthogonal axes called principal components.
- The first principal component captures the most variance, the second captures the next most, and so on.
- PCA is unsupervised and does not use class labels.

### 2. K-Means Clustering

K-Means groups data into K clusters based on feature similarity.

- It minimizes the intra-cluster distance.
- The clustering can be visualized better in 2D after PCA.

## Dataset Information

**Dataset Name:** Wine Dataset

**Dataset Source:** Scikit-learn

**Dataset Loading Function:** load_wine()

The Wine dataset contains:
- 178 records.
- 13 numerical features.
- 3 wine classes.

## Libraries Used

- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Workflow

1. Load the Wine dataset.
2. Standardize the features.
3. Apply PCA to reduce dimensions to 2.
4. Use K-Means to cluster the data in 2D.
5. Visualize the clusters.
6. Compare clusters to actual labels to analyze separation.
7. Compute Silhouette Score to measure clustering quality.

## Explained Variance

Explained variance ratio indicates how much information is retained by each principal component.

The first two principal components are used to represent the original 13 features in a 2D space.

The total explained variance is calculated by adding the explained variance ratios of PC1 and PC2.

## Acceptance Criteria

1. Dataset used (Wine or Iris), PCA applied and explained variance shown.
2. K-Means applied to 2D PCA data.
3. Cluster visualization created.
4. Silhouette Score computed.
5. Result analyzed.

## Project Structure

```text
AIML_Assignment_10_PCA_KMeans/
|
|-- main.py
|-- README.md
```

## Installation

Install the required libraries:

```bash
python -m pip install pandas numpy matplotlib scikit-learn
```

## Execution

Run the program in VS Code terminal:

```bash
python main.py
```

## Expected Output

- First five records of the Wine dataset.
- Original dataset shape.
- Standardized features.
- PCA reduced dataset with 2 components.
- Explained variance ratio.
- Total explained variance.
- K-Means cluster labels.
- K-Means cluster visualization.
- Actual Wine class visualization.
- Comparison of actual classes and predicted clusters.
- Silhouette Score.
- Result analysis.

## Viva Questions and Answers

### Q1. What are Principal Components? Explain the significance of the First Principal Component (PC1) and Second Principal Component (PC2).

Principal Components are new orthogonal axes created by PCA to represent the original data in fewer dimensions.

**PC1 (First Principal Component):**
- Captures the maximum possible variance in the dataset.
- Contains the most information among the principal components.

**PC2 (Second Principal Component):**
- Captures the second-highest variance.
- Is perpendicular (orthogonal) to PC1.

Both components help reduce the dimensions of data while retaining important information.

### Q2. Why is feature standardization required before applying PCA? Explain the role of StandardScaler() in Scikit-learn.

Feature standardization is required because different features may have different scales and ranges.

Features with larger numerical values can dominate PCA if standardization is not performed.

StandardScaler() converts features to a common scale by making their mean approximately 0 and standard deviation approximately 1.

In Python, we use:

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Q3. What is explained variance ratio in PCA? How does it help in deciding the number of principal components?

Explained variance ratio indicates the proportion of total variance captured by each principal component.

For example:
- PC1 captures the highest variance.
- PC2 captures the next highest variance.

The cumulative explained variance helps decide how many principal components are needed to retain sufficient information.

In this experiment, we use two principal components to reduce the Wine dataset from 13 features to 2 dimensions.

### Q4. Differentiate between supervised and unsupervised learning. Why is PCA considered an unsupervised learning technique?

**Supervised Learning:**
- Uses labelled data.
- Learns from input features and known output labels.
- Example: Classification and Regression.

**Unsupervised Learning:**
- Uses unlabelled data.
- Finds patterns and groups in data.
- Example: Clustering and PCA.

PCA is considered an unsupervised learning technique because it identifies patterns and reduces dimensions without using class labels.

## Conclusion

In this experiment, we applied PCA to reduce the Wine dataset from 13 features to 2 principal components.

Although some variance is lost (only approximately 55% retained), the PCA-transformed data still preserved meaningful structure, allowing K-Means clustering to produce visibly distinct clusters.

The Silhouette Score further helped evaluate clustering performance in the reduced 2D space.

This shows that PCA is effective not only for visualization but also for dimensionality reduction before clustering, especially when data is high-dimensional.

## Author

**Name:** Prabhav

**Branch:** B.Tech Computer Science and Engineering

**University:** MIT ADT University, Pune

**Assignment:** 10
