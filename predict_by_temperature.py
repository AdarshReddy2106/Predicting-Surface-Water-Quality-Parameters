import pandas as pd
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load the cleaned data
print("Loading data and training model...")
df = pd.read_csv("ENV_Project_cleaned.csv")

# Prepare features and target
X = df[['Temperature', 'Parameter', 'Location']]
y = df['Value']

# Build preprocessing pipeline
numeric_features = ['Temperature']
categorical_features = ['Parameter', 'Location']

numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Create and train model
model = LinearRegression()
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', model)
])

pipeline.fit(X, y)
print("Model trained successfully!\n")

# Get unique parameters and locations
all_parameters = df['Parameter'].unique()
all_locations = df['Location'].unique()

# Interactive prediction loop
while True:
    print("="*80)
    temp_input = input("\nEnter temperature to predict (or 'quit' to exit): ")
    
    if temp_input.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break
    
    try:
        target_temperature = float(temp_input)
    except ValueError:
        print("Invalid input. Please enter a number.")
        continue
    
    print(f"\nPredicting all experimental values at {target_temperature}°C...")
    print("-"*80)
    
    # Create predictions for all combinations
    predictions = []
    for param in all_parameters:
        for location in all_locations:
            pred_data = pd.DataFrame({
                'Temperature': [target_temperature],
                'Parameter': [param],
                'Location': [location]
            })
            predicted_value = pipeline.predict(pred_data)[0]
            predictions.append({
                'Parameter': param,
                'Location': location,
                'Predicted_Value': predicted_value
            })
    
    predictions_df = pd.DataFrame(predictions)
    
    # Display results by location
    print("\nPREDICTED VALUES BY LOCATION:")
    print("="*80)
    for location in all_locations:
        print(f"\n{location}:")
        loc_data = predictions_df[predictions_df['Location'] == location]
        for _, row in loc_data.iterrows():
            print(f"  {row['Parameter']:20s}: {row['Predicted_Value']:10.2f}")
    
    # Pivot table view
    pivot_predictions = predictions_df.pivot(index='Location', columns='Parameter', values='Predicted_Value')
    print("\n" + "="*80)
    print("PIVOT TABLE VIEW:")
    print("="*80)
    print(pivot_predictions.to_string())
    
    # Save to file
    output_filename = f"predictions_temp_{int(target_temperature)}.csv"
    predictions_df.to_csv(output_filename, index=False)
    print(f"\nPredictions saved to '{output_filename}'")
