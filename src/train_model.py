import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import joblib

# --- Step 1: Load Real Dataset ---
print("Loading real dataset from 'your_dataset.csv'...")

try:
    data = pd.read_csv('data/your_dataset.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'your_dataset.csv' not found.")
    print("Please make sure you have created this file and populated it with data.")
    exit()

# --- Step 2: Data Preprocessing and Feature Engineering ---
print("\n--- Step 2: Data Preprocessing and Feature Engineering ---")

# Drop rows with missing values
data = data.dropna()

# Drop unused or overly detailed columns
columns_to_drop = [
    'ID', 'Description', 'End_Time', 'Start_Lat', 'Start_Lng',
    'End_Lat', 'End_Lng', 'Street', 'Zipcode', 'Airport_Code',
    'Country', 'Weather_Timestamp'
]
data = data.drop(columns=columns_to_drop, axis=1, errors='ignore')

# Fix timestamp parsing with nanoseconds
data['Start_Time'] = pd.to_datetime(data['Start_Time'], format='%Y-%m-%d %H:%M:%S.%f', errors='coerce')
data = data.dropna(subset=['Start_Time'])

# Extract temporal features
data['Day_of_Week'] = data['Start_Time'].dt.dayofweek
data['Hour_of_Day'] = data['Start_Time'].dt.hour
data['Month'] = data['Start_Time'].dt.month
data = data.drop(columns=['Start_Time'])

# Define binary target for accident prediction
data['high_severity'] = (data['Severity'] >= 3).astype(int)

# Synthetic insurance premium-related columns
data['insurance_premium'] = np.random.normal(1500, 500, len(data))
data['car_age'] = np.random.randint(1, 15, len(data))
data['driver_age'] = np.random.randint(18, 75, len(data))
data['driving_history'] = np.random.randint(0, 5, len(data))

# Define features and targets
X_accident = data.drop(['Severity', 'high_severity', 'insurance_premium', 'car_age', 'driver_age', 'driving_history'], axis=1)
y_accident = data['high_severity']

X_premium = data[['car_age', 'driver_age', 'driving_history']]
y_premium = data['insurance_premium']

# Handle categorical variables
categorical_cols = X_accident.select_dtypes(include=['object']).columns

# One-hot encode only low-cardinality categorical columns
low_card_cols = [col for col in categorical_cols if X_accident[col].nunique() < 50]
high_card_cols = [col for col in categorical_cols if col not in low_card_cols]

# Label encode high-cardinality categorical columns
for col in high_card_cols:
    le = LabelEncoder()
    X_accident[col] = le.fit_transform(X_accident[col].astype(str))

# One-hot encode low-cardinality categorical columns
X_accident = pd.get_dummies(X_accident, columns=low_card_cols, drop_first=True)

# Split data into train/test sets
X_accident_train, X_accident_test, y_accident_train, y_accident_test = train_test_split(
    X_accident, y_accident, test_size=0.2, random_state=42
)
X_premium_train, X_premium_test, y_premium_train, y_premium_test = train_test_split(
    X_premium, y_premium, test_size=0.2, random_state=42
)

print(f"Accident prediction training set size: {len(X_accident_train)}")
print(f"Premium prediction training set size: {len(X_premium_train)}")

# Save the column order for later
joblib.dump(X_accident_train.columns, 'accident_features.pkl')
joblib.dump(X_premium_train.columns, 'premium_features.pkl')

# --- Step 3: Train Accident Prediction Model ---
print("\n--- Step 3: Training the Accident Prediction Model ---")
accident_model = RandomForestClassifier(n_estimators=100, random_state=42)
accident_model.fit(X_accident_train, y_accident_train)
joblib.dump(accident_model, 'accident_model.pkl')
print("Accident model saved as 'accident_model.pkl'.")

# --- Step 4: Evaluate Accident Model ---
print("\n--- Step 4: Evaluating the Accident Prediction Model ---")
y_accident_pred = accident_model.predict(X_accident_test)
accuracy = accuracy_score(y_accident_test, y_accident_pred)
print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(classification_report(y_accident_test, y_accident_pred))

# --- Step 5: Train Insurance Premium Prediction Model ---
print("\n--- Step 5: Training the Insurance Premium Prediction Model ---")
premium_model = RandomForestRegressor(n_estimators=100, random_state=42)
premium_model.fit(X_premium_train, y_premium_train)
joblib.dump(premium_model, 'premium_model.pkl')
print("Premium model saved as 'premium_model.pkl'.")

# --- Step 6: Evaluate Premium Model ---
print("\n--- Step 6: Evaluating the Insurance Premium Prediction Model ---")
y_premium_pred = premium_model.predict(X_premium_test)
mae = mean_absolute_error(y_premium_test, y_premium_pred)
print(f"Mean Absolute Error: ${mae:.2f}")
