import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors

print("--- Step 1: Generating Mock Bangladesh Ride & Vehicle Data ---")

# 1. Simulate Ride-Hailing Data (Inspired by Pathao & Uber Datasets)
np.random.seed(42)
n_samples = 1000

ride_data = pd.DataFrame({
    'Distance_KM': np.random.uniform(1, 15, n_samples),
    'Hour_of_Day': np.random.randint(0, 24, n_samples),
    'Vehicle_Type': np.random.choice(['Moto', 'CNG', 'Car_Mini', 'Car_X'], n_samples),
    'Payment_Method': np.random.choice(['Cash', 'bKash', 'Digital_Card'], n_samples, p=[0.6, 0.3, 0.1]),
    # Target: 1 = Trip Completed, 0 = Driver Cancelled (Drivers prefer Cash & shorter trips in peak rush hours)
    'Trip_Completed': np.random.choice([0, 1], n_samples, p=[0.25, 0.75])
})

# 2. Simulate Car Showroom Inventory for Recommendation System
# Specs: [Budget (Lakh BDT), Ground Clearance (mm), Fuel Efficiency (km/L)]
car_inventory = pd.DataFrame({
    'Car_Model': ['Toyota Aqua (Hybrid)', 'Toyota Axio', 'Toyota Prado', 'Honda Vezel', 'Toyota Raize', 'Suzuki Alto'],
    'Budget_Lakh': [20, 22, 120, 32, 26, 10],
    'Ground_Clearance': [140, 150, 220, 185, 200, 160],
    'Fuel_Efficiency': [22, 15, 8, 18, 16, 20]
})


print("\n--- Step 2: Processing Data & Training Anti-Cancellation Classifier ---")

# Separate features and target
X_ride = ride_data[['Distance_KM', 'Hour_of_Day', 'Vehicle_Type', 'Payment_Method']]
y_ride = ride_data['Trip_Completed']

# Handle categorical and numeric features using scikit-learn Pipeline
numeric_features = ['Distance_KM', 'Hour_of_Day']
categorical_features = ['Vehicle_Type', 'Payment_Method']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(), categorical_features)
    ])

# Define the ML Classifier model
classifier_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Split and train
X_train, X_test, y_train, y_test = train_test_split(X_ride, y_ride, test_size=0.2, random_state=42)
classifier_pipeline.fit(X_train, y_train)

# Test operational accuracy
accuracy = classifier_pipeline.score(X_test, y_test)
print(f"Anti-Cancellation Model Trained. Validation Accuracy: {accuracy * 100:.2f}%")


print("\n--- Step 3: Training the Car Recommendation Engine ---")

# Extract numeric specs for KNN to calculate mathematical similarity
features_recommendation = car_inventory[['Budget_Lakh', 'Ground_Clearance', 'Fuel_Efficiency']]

scaler = StandardScaler()
scaled_car_specs = scaler.fit_transform(features_recommendation)

# Train KNN Model
recommendation_engine = NearestNeighbors(n_neighbors=2, metric='euclidean')
recommendation_engine.fit(scaled_car_specs)
print("Car Recommendation Engine trained successfully.")


print("\n--- Step 4: Running Live Demonstrations for Course Assignment ---")

# Demo 1: Predict if a driver will cancel a requested trip
mock_request = pd.DataFrame({
    'Distance_KM': [12.5],
    'Hour_of_Day': [17],  # 5 PM Office Rush Hour
    'Vehicle_Type': ['Car_Mini'],
    'Payment_Method': ['Digital_Card'] # Drivers typically dislike digital payment during rush hours
})

prediction = classifier_pipeline.predict(mock_request)
prob = classifier_pipeline.predict_proba(mock_request)[0][1]

print(f"Testing Live Match Request (12km, 5 PM, Digital Card Payment):")
if prediction[0] == 1:
    print(f" -> Result: Safe Match! (Completion Probability: {prob*100:.1f}%)")
else:
    print(f" -> Result: High Cancellation Risk! (Completion Probability: {prob*100:.1f}%). Rerouting backend match...")

# Demo 2: Recommend a car based on a Bangladeshi buyer's requirements
# Buyer criteria: Budget ~25 Lakh BDT, Needs High Ground Clearance (200mm) for monsoons, Wants ~15 km/L efficiency
buyer_profile = np.array([[25, 200, 15]])
scaled_buyer = scaler.transform(buyer_profile)

distances, indices = recommendation_engine.kneighbors(scaled_buyer)

print(f"\nTesting Car Recommendation for Buyer (Budget: 25L, Needs high clearance for waterlogging):")
for idx in indices[0]:
    match = car_inventory.iloc[idx]
    print(f" -> Recommended: {match['Car_Model']} | Price: {match['Budget_Lakh']} Lakh | Clearance: {match['Ground_Clearance']}mm")