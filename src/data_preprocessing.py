import pandas as pd

def load_data(file_path):
    """Load dataset from CSV file."""
    try:
        df = pd.read_csv(file_path)
        print(f"✅ Data loaded successfully with {df.shape[0]} rows and {df.shape[1]} columns.")
        return df
    except FileNotFoundError:
        print("❌ File not found. Please check the path.")
        return None

def clean_data(df):
    """Clean dataset: handle missing values & duplicates."""
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    
    # Fill missing numeric values with median
    numeric_cols = df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        df[col].fillna(df[col].median(), inplace=True)
    
    # Fill missing string values with 'Unknown'
    string_cols = df.select_dtypes(include=["object"]).columns
    for col in string_cols:
        df[col].fillna("Unknown", inplace=True)
    
    print("✅ Data cleaned successfully.")
    return df

if __name__ == "__main__":
    # Example usage
    data_path = "data/spotify_dataset.csv"
    df = load_data(data_path)
    if df is not None:
        df = clean_data(df)
        print(df.head())
