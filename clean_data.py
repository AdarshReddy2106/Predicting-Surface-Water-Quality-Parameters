import pandas as pd
import numpy as np

# Read the Excel file
file_path = "ENV_Project.xlsx"
df = pd.read_excel(file_path, sheet_name="Sheet1", header=None)

# Define the mapping of columns to temperatures for main parameters
column_to_temp = {
    3: 34,   # Day 1
    10: 28,  # Day 2
    21: 26,  # Day 3
    28: 29,  # Day 4
    33: 30,  # Day 5
    39: 33   # Day 6
}

locations = ["Nila Fountain", "C06", "D03", "Sahyadri Runoff"]

# Create clean dataset
clean_data = []

# 1. Extract Ph, EC, TURBIDITY, COD (location in column 9, data in standard columns)
simple_params = {
    'Ph': (3, 6),
    'EC': (10, 13),
    'TURBIDITY': (17, 20),
    'COD': (24, 27),
}

for param_name, (start_row, end_row) in simple_params.items():
    for row_idx in range(start_row, end_row + 1):
        location = df.iloc[row_idx, 9] if pd.notna(df.iloc[row_idx, 9]) else None
        if isinstance(location, str):
            location = location.strip()
        
        if location and location in locations:
            for col_idx, temperature in column_to_temp.items():
                if col_idx < df.shape[1]:
                    value = df.iloc[row_idx, col_idx]
                    if pd.notna(value) and value != '':
                        try:
                            clean_data.append({
                                'Temperature': temperature,
                                'Parameter': param_name,
                                'Location': location,
                                'Value': float(value)
                            })
                        except (ValueError, TypeError):
                            pass

# 2. Extract SOLIDS (TS, TFS, TVS) - location in column 2, data in columns 3,4,5 for day 1
solids_configs = {
    34: {'TS': 3, 'TFS': 4, 'TVS': 5},      # Day 1 (columns 3,4,5)
    28: {'TS': 10, 'TFS': 11, 'TVS': 12},   # Day 2 (columns 10,11,12)
    26: {'TS': 21, 'TFS': 22, 'TVS': 23},   # Day 3 (columns 21,22,23)
    29: {'TS': 28, 'TFS': 29, 'TVS': 30},   # Day 4 (columns 28,29,30)
}

for row_idx in range(31, 35):  # SOLIDS rows 31-34
    location = df.iloc[row_idx, 2] if pd.notna(df.iloc[row_idx, 2]) else None
    if isinstance(location, str):
        location = location.strip()
    
    if location and location in locations:
        for temp, cols in solids_configs.items():
            for param_suffix, col_idx in cols.items():
                if col_idx < df.shape[1]:
                    value = df.iloc[row_idx, col_idx]
                    if pd.notna(value) and value != '':
                        try:
                            clean_data.append({
                                'Temperature': temp,
                                'Parameter': f'SOLIDS_{param_suffix}',
                                'Location': location,
                                'Value': float(value)
                            })
                        except (ValueError, TypeError):
                            pass

# 3. Extract ACIDITY (MO and PH) - location in column 2
acidity_configs = {
    34: {'MO': 3, 'PH': 4},       # Day 1
    28: {'MO': 10, 'PH': 11},     # Day 2
    26: {'MO': 21, 'PH': 22},     # Day 3
    29: {'MO': 28, 'PH': 29},     # Day 4
}

for row_idx in range(39, 43):  # ACIDITY rows 39-42
    location = df.iloc[row_idx, 2] if pd.notna(df.iloc[row_idx, 2]) else None
    if isinstance(location, str):
        location = location.strip()
    
    if location and location in locations:
        for temp, cols in acidity_configs.items():
            for param_suffix, col_idx in cols.items():
                if col_idx < df.shape[1]:
                    value = df.iloc[row_idx, col_idx]
                    if pd.notna(value) and value != '':
                        try:
                            clean_data.append({
                                'Temperature': temp,
                                'Parameter': f'ACIDITY_{param_suffix}',
                                'Location': location,
                                'Value': float(value)
                            })
                        except (ValueError, TypeError):
                            pass

# 4. Extract ALKALINITY (TOTAL and PH) - location in column 2
alkalinity_configs = {
    34: {'TOTAL': 3, 'PH': 4},    # Day 1
    28: {'TOTAL': 10, 'PH': 11},  # Day 2
    26: {'TOTAL': 21, 'PH': 22},  # Day 3
    29: {'TOTAL': 28, 'PH': 29},  # Day 4
}

for row_idx in range(48, 52):  # ALKALINITY rows 48-51
    location = df.iloc[row_idx, 2] if pd.notna(df.iloc[row_idx, 2]) else None
    if isinstance(location, str):
        location = location.strip()
    
    if location and location in locations:
        for temp, cols in alkalinity_configs.items():
            for param_suffix, col_idx in cols.items():
                if col_idx < df.shape[1]:
                    value = df.iloc[row_idx, col_idx]
                    if pd.notna(value) and value != '':
                        try:
                            clean_data.append({
                                'Temperature': temp,
                                'Parameter': f'ALKALINITY_{param_suffix}',
                                'Location': location,
                                'Value': float(value)
                            })
                        except (ValueError, TypeError):
                            pass

# Create DataFrame
clean_df = pd.DataFrame(clean_data)

# Save cleaned data
if len(clean_df) > 0:
    clean_df.to_csv("ENV_Project_cleaned.csv", index=False, encoding='utf-8')
    clean_df.to_excel("ENV_Project_cleaned.xlsx", index=False)
    
    print("\nSUCCESS: Cleaned data saved!")
    print(f"Total records: {len(clean_df)}")
    print("\nSample data:")
    print(clean_df.head(15))
    print("\nData summary by parameter:")
    print(clean_df.groupby('Parameter').size().sort_index())
    print("\nData summary by location:")
    print(clean_df.groupby('Location').size())
    print("\nData summary by temperature:")
    print(clean_df.groupby('Temperature').size().sort_index())
    print("\nAll parameters extracted successfully!")
else:
    print("ERROR: No data was extracted.")