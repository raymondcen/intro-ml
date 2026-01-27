# Load data and prepare for KMeans clustering
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the ml-latest-small-clean dataset
ml_small_clean = pd.read_csv('notebook/data/ml-latest-small-clean.csv')
print("Dataset shape:", ml_small_clean.shape)
print("\nColumn names:")
print(ml_small_clean.columns.tolist())
print("\nFirst few rows:")
ml_small_clean.head()

# Create features for clustering (at least 5 numerical features)
np.random.seed(42)
df = ml_small_clean.copy()

# Create 5 numerical features (excluding rating since it's the label):
# 1. userId (numeric)
# 2. movieId (numeric) 
# 3. imdbId (numeric)
# 4. tmdbId (numeric)
# 5. timestamp_year (extract year from timestamp)

# Extract year from timestamp (already in datetime format)
df['timestamp_year'] = df['timestamp'].apply(lambda x: pd.to_datetime(x).year)

# Select features for clustering (excluding rating)
feature_cols = ['userId', 'movieId', 'imdbId', 'tmdbId', 'timestamp_year']

# Drop rows with missing values in the selected features
df_clean = df[feature_cols].dropna()
X = df_clean.values

print(f"Dataset shape: {X.shape}")
print(f"Number of features: {X.shape[1]}")
print(f"Features used: {feature_cols}\n")

# Display formatted data
df = pd.DataFrame(X, columns=feature_cols)
print(df.head(5))

# Standardize the features for KMeans
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Data standardized. Shape: {X_scaled.shape}")

# Perform KMeans with three different k values: 3, 5, and 7
k_values = [2, 4, 6]
kmeans_models = {}
cluster_labels = {}

for k in k_values: 
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    
    kmeans_models[k] = kmeans
    cluster_labels[k] = labels


# Visualization 1: k=2
plt.figure(figsize=(8, 6))
scatter = plt.scatter(df['userId'], df['movieId'], c=cluster_labels[2], alpha=0.6)
plt.xlabel('User ID')
plt.ylabel('Movie ID')
plt.title('KMeans Clustering (k=2)')
plt.show()

# Visualization 2: k=4
plt.figure(figsize=(8, 6))
scatter = plt.scatter(df['userId'], df['movieId'], c=cluster_labels[4], alpha=0.6)
plt.xlabel('User ID')
plt.ylabel('Movie ID')
plt.title('KMeans Clustering (k=4)')
plt.show()

# Visualization 3: k=6
plt.figure(figsize=(8, 6))
scatter = plt.scatter(df['userId'], df['movieId'], c=cluster_labels[6], alpha=0.6)
plt.xlabel('User ID')
plt.ylabel('Movie ID')
plt.title('KMeans Clustering (k=6)')
plt.show()


from sklearn.decomposition import PCA
# Apply PCA to reduce from 5D to 3D
pca = PCA(n_components=3, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# Create DataFrame to display the 3D data
df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2', 'PC3'])

print(f"Original shape: {X_scaled.shape}")
print(f"PCA reduced shape: {X_pca.shape}")
print(f"\nExplained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {pca.explained_variance_ratio_.sum():.4f}")
print(f"\nFirst few rows of 3D PCA data:")
print(df_pca.head(20))

# Perform KMeans clustering on 3D PCA data with different k values
k_values_pca = [3, 4, 5]
kmeans_models_pca = {}
cluster_labels_pca = {}

for k in k_values_pca:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    kmeans_models_pca[k] = kmeans
    cluster_labels_pca[k] = labels

# Evaluate clustering quality using inertia (within-cluster sum of squares)
print("Clustering evaluation for different k values:")
print("=" * 50)
for k in k_values_pca:
    inertia = kmeans_models_pca[k].inertia_
    print(f"k={k}: Inertia = {inertia:.2f}")
    
# Based on the elbow method and inertia values, we'll select the best k
best_k = 4  # We'll justify this choice after seeing the results


# Create 3D visualization for the best k value (k=4)
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], 
                     c=cluster_labels_pca[best_k], 
                     alpha=0.6)

ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_zlabel('PC3')
ax.set_title(f'3D KMeans Clustering with PCA (k={best_k})')
plt.show()


from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Use a sample for hierarchical clustering (full dataset requires too much memory)
np.random.seed(42)
sample_size = 5000
sample_indices = np.random.choice(X_scaled.shape[0], size=sample_size, replace=False)
X_sample = X_scaled[sample_indices]

# Perform hierarchical clustering on the sample
hierarchical = AgglomerativeClustering(n_clusters=4, linkage='ward')
hierarchical_labels = hierarchical.fit_predict(X_sample)

print(f"Hierarchical clustering completed with 4 clusters")
print(f"Sample size: {sample_size}")
print(f"Cluster distribution: {np.bincount(hierarchical_labels)}")


# Create dendrogram using scipy
linkage_matrix = linkage(X_sample, method='ward')

plt.figure(figsize=(12, 6))
dendrogram(linkage_matrix)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.show()

# Visualize hierarchical clustering results
df_sample = df.iloc[sample_indices]
plt.figure(figsize=(8, 6))
plt.scatter(df_sample['userId'], df_sample['movieId'], c=hierarchical_labels, alpha=0.6)
plt.xlabel('User ID')
plt.ylabel('Movie ID')
plt.title('Hierarchical Clustering Results')
plt.show()