import pandas as pd
import numpy as np

def clean_and_engineer_features(input_csv_path, output_csv_path):
    """
    Loads raw accident data from CSV, cleans it, performs feature engineering,
    and saves the processed data as a new CSV file.
    
    Args:
        input_csv_path (str): Path to the raw dataset CSV file.
        output_csv_path (str): Path where cleaned dataset CSV will be saved.
    """
    print(f"Loading raw dataset from '{input_csv_path}'...")
    try:
        data = pd.read_csv(input_csv_path)
        print("Dataset loaded successfully.")
    except FileNotFoundError:
        print(f"Error: File '{input_csv_path}' not found.")
        return

    # Drop rows with missing values
    data = data.dropna()

    # Drop unused or overly detailed columns
    columns_to_drop = [
        'ID', 'Description', 'End_Time', 'Start_Lat', 'Start_Lng',
        'End_Lat', 'End_Lng', 'Street', 'Zipcode', 'Airport_Code',
        'Country', 'Weather_Timestamp'
    ]
    data = data.drop(columns=columns_to_drop, axis=1, errors='ignore')

    # Fix timestamp parsing with nanoseconds, drop invalid timestamps
    data['Start_Time'] = pd.to_datetime(data['Start_Time'], format='%Y-%m-%d %H:%M:%S.%f', errors='coerce')
    data = data.dropna(subset=['Start_Time'])

    # Extract temporal features from timestamp
    data['Day_of_Week'] = data['Start_Time'].dt.dayofweek
    data['Hour_of_Day'] = data['Start_Time'].dt.hour
    data['Month'] = data['Start_Time'].dt.month
    data = data.drop(columns=['Start_Time'])

    # Create binary target for accident severity
    data['high_severity'] = (data['Severity'] >= 3).astype(int)

    # Add synthetic features for insurance premium modeling
    np.random.seed(42)  # for reproducibility
    data['insurance_premium'] = np.random.normal(1500, 500, len(data))
    data['car_age'] = np.random.randint(1, 15, len(data))
    data['driver_age'] = np.random.randint(18, 75, len(data))
    data['driving_history'] = np.random.randint(0, 5, len(data))

    print("Feature engineering completed.")

    # Save cleaned and feature-engineered dataset
    data.to_csv(output_csv_path, index=False)
    print(f"Cleaned data saved to '{output_csv_path}'.")


if __name__ == "__main__":
    # Example usage: adjust paths as needed
    clean_and_engineer_features('data/your_dataset.csv', 'data/cleaned_dataset.csv')
