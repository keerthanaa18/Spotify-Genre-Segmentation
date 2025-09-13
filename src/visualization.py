import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_feature_distributions(df, output_dir="visuals"):
    """Plot distributions for numeric features."""
    os.makedirs(output_dir, exist_ok=True)
    numeric_cols = df.select_dtypes(include=["number"]).columns
    
    for col in numeric_cols:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[col], kde=True, bins=30, color="skyblue")
        plt.title(f"Distribution of {col}")
        plt.savefig(f"{output_dir}/distribution_{col}.png")
        plt.close()
    print("✅ Feature distributions saved.")

def plot_correlation_matrix(df, output_dir="visuals"):
    """Plot and save correlation matrix heatmap."""
    os.makedirs(output_dir, exist_ok=True)
    numeric_df = df.select_dtypes(include=["number"])
    
    plt.figure(figsize=(12, 8))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Matrix")
    plt.savefig(f"{output_dir}/correlation_matrix.png")
    plt.close()
    print("✅ Correlation matrix saved.")

def plot_genre_counts(df, genre_column="playlist_genre", output_dir="visuals"):
    """Plot the count of songs per genre."""
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x=genre_column, order=df[genre_column].value_counts().index, palette="viridis")
    plt.xticks(rotation=45)
    plt.title("Song Count per Genre")
    plt.savefig(f"{output_dir}/genre_counts.png")
    plt.close()
    print("✅ Genre count plot saved.")

if __name__ == "__main__":
    import pandas as pd
    from data_preprocessing import load_data, clean_data

    df = load_data("data/spotify_dataset.csv")
    if df is not None:
        df = clean_data(df)
        plot_feature_distributions(df)
        plot_correlation_matrix(df)
        plot_genre_counts(df)
