import pandas as pd
import numpy as np
import joblib

# --- Step 1: Load pre-trained models and feature columns ---
print("Loading pre-trained models...")
try:
    accident_model = joblib.load('accident_model.pkl')
    premium_model = joblib.load('premium_model.pkl')
    accident_features = joblib.load('accident_features.pkl')
    premium_features = joblib.load('premium_features.pkl')
    print("Models and features loaded successfully.")
except FileNotFoundError:
    print("Error: Models and feature files not found.")
    print("Please run 'train_models.py' first to train and save the models.")
    exit()

# --- Step 2: Making a Prediction for a New Scenario ---
print("\n--- Step 2: Making a prediction for a new scenario ---")

def predict_scenario(input_data):
    """
    Predicts the accident severity and insurance premium for a new scenario.
    
    This function takes a dictionary of features for a new scenario and
    uses the pre-trained models to make predictions.
    """
    # Create a DataFrame for the new input
    new_accident_data = pd.DataFrame([input_data], columns=accident_features)
    new_premium_data = pd.DataFrame([input_data], columns=premium_features)

    # Convert categorical features to a one-hot encoded format consistent with the training data
    # Note: We assume the input data already has the categorical features in a usable format for this example.
    # In a full application, you would handle this more robustly.

    # Predict high severity accident risk (probability)
    accident_risk_prob = accident_model.predict_proba(new_accident_data)[:, 1][0]
    
    # Predict the insurance premium
    predicted_premium = premium_model.predict(new_premium_data)[0]
    
    return accident_risk_prob, predicted_premium

# --- Define a new scenario to predict (adjust these values) ---
# NOTE: The features here are simplified for demonstration. You would need to
# provide all features required by the trained model.
# For the insurance premium model, we're using a placeholder.
new_scenario = {
    'car_age': 3,
    'driver_age': 25,
    'driving_history': 1,
    'Severity': 1, # Placeholder value, as this is the target
    'Distance(mi)': 0.1,
    'Temperature(F)': 75.0,
    'Humidity(%)': 60.0,
    'Pressure(in)': 29.5,
    'Visibility(mi)': 10.0,
    'Wind_Speed(mph)': 8.0,
    'Precipitation(in)': 0.0,
    'Amenity': 0,
    'Bump': 0,
    'Crossing': 0,
    'Give_Way': 0,
    'Junction': 0,
    'No_Exit': 0,
    'Railway': 0,
    'Roundabout': 0,
    'Station': 0,
    'Stop': 0,
    'Traffic_Calming': 0,
    'Traffic_Signal': 0,
    'Turning_Loop': 0,
    'Day_of_Week': 0,
    'Hour_of_Day': 10,
    'Month': 8,
    'Sunrise_Sunset_Night': 0,
    'Civil_Twilight_Night': 0,
    'Nautical_Twilight_Night': 0,
    'Astronomical_Twilight_Night': 0,
    'City_Sacramento': 1, # Example of one-hot encoded city
    'County_Sacramento': 1,
    'State_CA': 1,
    'Timezone_US/Pacific': 1,
    'Weather_Condition_Clear': 1,
    'Wind_Direction_SW': 1,
}

# The above one-hot encoded values are examples. You will need to create
# them based on the actual categorical values present in your dataset.

risk, premium = predict_scenario(new_scenario)

print(f"Predicted probability of a high severity accident: {risk * 100:.2f}%")
print(f"Predicted annual insurance premium: ${premium:.2f}")

