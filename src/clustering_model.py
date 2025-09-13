import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_clustering(df, features, n_clusters=5, output_dir="visuals"):
    """Perform KMeans clustering and save cluster plots."""
    os.makedirs(output_dir, exist_ok=True)

    # Select features
    X = df[features]

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    print(f"✅ Clustering done with {n_clusters} clusters.")

    # Plot clusters (only if there are at least 2 features)
    if len(features) >= 2:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(
            x=df[features[0]],
            y=df[features[1]],
            hue=df["Cluster"],
            palette="viridis"
        )
        plt.title(f"K-Means Clustering ({features[0]} vs {features[1]})")
        plt.savefig(f"{output_dir}/clusters.png")
        plt.close()
        print("✅ Cluster plot saved.")

    return df, kmeans

if __name__ == "__main__":
    from data_preprocessing import load_data, clean_data

    data_path = "data/spotify_dataset.csv"
    df = load_data(data_path)
    if df is not None:
        df = clean_data(df)
        # Example: use 'danceability' and 'energy' for clustering
        df, model = perform_clustering(df, features=["danceability", "energy"], n_clusters=5)
        print(df[["danceability", "energy", "Cluster"]].head())
