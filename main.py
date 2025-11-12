import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Load the cleaned data
file_name = "ENV_Project_cleaned.csv"
try:
    df = pd.read_csv(file_name, encoding='utf-8')
    print(f"Successfully loaded '{file_name}'.")
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nParameters: {sorted(df['Parameter'].unique())}")
    print(f"Locations: {sorted(df['Location'].unique())}")
    print(f"Temperatures: {sorted(df['Temperature'].unique())}")

    # Train separate models for each Parameter-Location combination
    print("\n" + "="*60)
    print("TRAINING MODELS FOR EACH PARAMETER-LOCATION COMBINATION")
    print("="*60)
    
    models = {}
    performance = []
    
    all_parameters = df['Parameter'].unique()
    all_locations = df['Location'].unique()
    
    for param in all_parameters:
        for location in all_locations:
            # Filter data for this parameter-location combination
            subset = df[(df['Parameter'] == param) & (df['Location'] == location)]
            
            if len(subset) < 3:
                continue
            
            X = subset[['Temperature']].values
            y = subset['Value'].values
            
            # Train Random Forest (better for non-linear relationships)
            model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=3)
            model.fit(X, y)
            
            # Store model
            key = f"{param}_{location}"
            models[key] = model
            
            # Calculate training score
            y_pred = model.predict(X)
            r2 = r2_score(y, y_pred)
            performance.append({
                'Parameter': param,
                'Location': location,
                'R2_Score': r2,
                'Samples': len(subset)
            })
    
    print(f"\nTrained {len(models)} models successfully!")
    
    # Show performance summary
    perf_df = pd.DataFrame(performance)
    print("\n" + "="*60)
    print("MODEL PERFORMANCE SUMMARY (R² SCORES)")
    print("="*60)
    
    # Overall statistics
    print(f"\nOverall R² Statistics:")
    print(f"  Mean R²:   {perf_df['R2_Score'].mean():.4f}")
    print(f"  Median R²: {perf_df['R2_Score'].median():.4f}")
    print(f"  Min R²:    {perf_df['R2_Score'].min():.4f}")
    print(f"  Max R²:    {perf_df['R2_Score'].max():.4f}")
    
    # By parameter
    print("\nR² Scores by Parameter:")
    param_scores = perf_df.groupby('Parameter')['R2_Score'].agg(['mean', 'min', 'max', 'count'])
    param_scores.columns = ['Mean_R2', 'Min_R2', 'Max_R2', 'Num_Locations']
    print(param_scores.to_string())
    
    # Detailed table
    print("\n" + "="*60)
    print("DETAILED R² SCORES FOR EACH MODEL")
    print("="*60)
    perf_sorted = perf_df.sort_values('R2_Score', ascending=False)
    print(f"\n{'Parameter':<20} {'Location':<20} {'R² Score':>10} {'Samples':>8}")
    print("-"*60)
    for _, row in perf_sorted.iterrows():
        print(f"{row['Parameter']:<20} {row['Location']:<20} {row['R2_Score']:>10.4f} {row['Samples']:>8}")

    # === PREDICT ALL VALUES FOR A GIVEN TEMPERATURE ===
    print("\n" + "="*60)
    print("PREDICT EXPERIMENTAL VALUES FOR GIVEN TEMPERATURE")
    print("="*60)
    
    # User input: Temperature to predict
    target_temperature = float(input("\nEnter temperature (e.g., 32): "))
    
    print(f"\nPredicting all experimental values at {target_temperature} degrees C...")
    print("\n" + "-"*80)
    
    # Create predictions
    predictions = []
    for param in all_parameters:
        for location in all_locations:
            key = f"{param}_{location}"
            if key in models:
                model = models[key]
                pred_value = model.predict([[target_temperature]])[0]
                
                # Apply constraints based on parameter type
                if 'Ph' in param:
                    pred_value = np.clip(pred_value, 0, 14)  # pH range
                elif 'TURBIDITY' in param or 'SOLIDS' in param or 'EC' in param:
                    pred_value = max(0, pred_value)  # Non-negative
                elif 'ACIDITY' in param or 'ALKALINITY' in param:
                    pred_value = max(0, pred_value)  # Non-negative
                elif 'COD' in param:
                    pred_value = max(0, pred_value)  # Non-negative
                
                predictions.append({
                    'Parameter': param,
                    'Location': location,
                    'Predicted_Value': round(pred_value, 2)
                })
    
    predictions_df = pd.DataFrame(predictions)
    
    # Pivot table view
    pivot_predictions = predictions_df.pivot(index='Location', columns='Parameter', values='Predicted_Value')
    
    print(f"\nPredicted experimental values at Temperature = {target_temperature}°C:")
    print("\n" + pivot_predictions.to_string())
    
    # Save predictions
    output_filename = f"predictions_temp_{int(target_temperature)}.csv"
    predictions_df.to_csv(output_filename, index=False)
    print(f"\nPredictions saved to '{output_filename}'")
    
    # Display by location
    print("\n" + "="*60)
    print("DETAILED PREDICTIONS BY LOCATION")
    print("="*60)
    for location in sorted(all_locations):
        print(f"\n{location}:")
        loc_data = predictions_df[predictions_df['Location'] == location].sort_values('Parameter')
        for _, row in loc_data.iterrows():
            print(f"  {row['Parameter']:20s}: {row['Predicted_Value']:10.2f}")

    # Visualization: Prediction trends for each parameter
    print("\nGenerating prediction trend plots...")
    
    temp_range = np.linspace(20, 40, 50)
    
    for param in all_parameters:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for location in all_locations:
            key = f"{param}_{location}"
            if key in models:
                model = models[key]
                predictions_trend = [model.predict([[t]])[0] for t in temp_range]
                
                # Apply constraints
                if 'Ph' in param:
                    predictions_trend = np.clip(predictions_trend, 0, 14)
                elif 'TURBIDITY' in param or 'SOLIDS' in param or 'EC' in param:
                    predictions_trend = np.maximum(predictions_trend, 0)
                elif 'ACIDITY' in param or 'ALKALINITY' in param or 'COD' in param:
                    predictions_trend = np.maximum(predictions_trend, 0)
                
                ax.plot(temp_range, predictions_trend, marker='', label=location, linewidth=2)
                
                # Plot actual data points
                actual_data = df[(df['Parameter'] == param) & (df['Location'] == location)]
                ax.scatter(actual_data['Temperature'], actual_data['Value'], s=100, alpha=0.6)
        
        ax.set_xlabel('Temperature (°C)', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(f'{param} vs Temperature', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plot_filename = f"trend_{param.replace('/', '_').replace(' ', '_')}.png"
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Saved trend plots for all parameters!")

    # Example Predictions
    print("\n" + "="*60)
    print("EXAMPLE PREDICTIONS")
    print("="*60)
    
    examples = [
        {'Temperature': 30, 'Parameter': 'Ph', 'Location': 'Nila Fountain'},
        {'Temperature': 28, 'Parameter': 'EC', 'Location': 'C06'},
        {'Temperature': 26, 'Parameter': 'TURBIDITY', 'Location': 'D03'},
        {'Temperature': 29, 'Parameter': 'SOLIDS_TS', 'Location': 'Sahyadri Runoff'},
    ]
    
    for example in examples:
        key = f"{example['Parameter']}_{example['Location']}"
        if key in models:
            model = models[key]
            prediction = model.predict([[example['Temperature']]])[0]
            
            # Apply constraints
            if 'Ph' in example['Parameter']:
                prediction = np.clip(prediction, 0, 14)
            elif example['Parameter'] in ['TURBIDITY', 'EC', 'COD'] or 'SOLIDS' in example['Parameter']:
                prediction = max(0, prediction)
            
            print(f"\nInput: {example}")
            print(f"Predicted Value: {prediction:.2f}")

    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)

except Exception as e:
    print(f"An error occurred: {e}")
    import traceback
    traceback.print_exc()