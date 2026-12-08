import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


if __name__ == "__main__":
    # 1. Synthetic multi-feature dataset + injected anomalies
    X, _ = make_blobs(n_samples=240, n_features=8, centers=3, cluster_std=1.1, random_state=42)
    outliers = np.array([[18.0] * 8, [-19.0] * 8, [15.5, -16.0, 14.0, -15.0, 13.0, -14.0, 12.0, -13.0]])
    X_full = np.vstack([X, outliers])

    X_scaled = StandardScaler().fit_transform(X_full)

    # 2. Centroid-based K-Means vs. Density-based DBSCAN (-1 labels noise/outliers)
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    km_labels = kmeans.fit_predict(X_scaled)

    dbscan = DBSCAN(eps=1.6, min_samples=5)
    db_labels = dbscan.fit_predict(X_scaled)
    noise_count = int(np.sum(db_labels == -1))

    print(f"K-Means cluster counts : {np.bincount(km_labels)}")
    print(f"DBSCAN detected noise  : {noise_count} outlier points (label = -1)")

    # 3. PCA Manifold Compression preserving >= 95% explained variance
    pca = PCA(n_components=0.95, random_state=42)
    X_reduced = pca.fit_transform(X_scaled)
    total_var = np.sum(pca.explained_variance_ratio_) * 100

    print(f"Original Dimensions    : {X_scaled.shape[1]}")
    print(f"PCA Retained Components: {X_reduced.shape[1]} ({total_var:.2f}% variance preserved)")
