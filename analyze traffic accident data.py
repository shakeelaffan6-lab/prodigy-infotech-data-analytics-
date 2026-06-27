import ssl
# Bypasses internal security certificate issues if downloading packages
ssl._create_default_https_context = ssl._create_unverified_context

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import numpy as np

# -------------------------------------------------------------------------
# STEP 1: Generate Realistic Traffic Accident Data
# -------------------------------------------------------------------------
print("--- Step 1: Simulating Traffic Accident Logs ---")

np.random.seed(42)
random.seed(42)

num_records = 400
road_conditions = ['Dry', 'Wet', 'Icy', 'Oil Spills']
weather_conditions = ['Clear', 'Rain', 'Snow', 'Fog']
locations = ['Main St & 5th Ave', 'Broadway & 42nd St', 'I-95 Highway Ex 4', 'Oak Rd Intersection', 'Pine St Market']

# Generate realistic hour spikes (Rush hour 8 AM and 5 PM)
hours = np.concatenate([
    np.random.normal(8, 1.5, int(num_records * 0.45)),  # Morning rush hour
    np.random.normal(17, 1.5, int(num_records * 0.45)), # Evening rush hour
    np.random.randint(0, 24, int(num_records * 0.10))   # Random times
])
hours = np.clip(hours, 0, 23).astype(int)

data = {
    'Hour_of_Day': hours,
    'Location': [random.choice(locations) for _ in range(num_records)],
    'Weather': [random.choice(weather_conditions) for _ in range(num_records)],
    'Road_Condition': [random.choice(road_conditions) for _ in range(num_records)]
}

df = pd.DataFrame(data)

# Inject realistic rules (e.g., if weather is Rain, make Road Condition 'Wet')
df.loc[df['Weather'] == 'Rain', 'Road_Condition'] = 'Wet'
df.loc[df['Weather'] == 'Snow', 'Road_Condition'] = 'Icy'

print(f"Dataset generated with {len(df)} accident records.")
print(df.head())

# -------------------------------------------------------------------------
# STEP 2: Analysis & Visualizations
# -------------------------------------------------------------------------
print("\n--- Step 2: Generating Insights & Plots ---")

# Plot 1: Time of Day Patterns (When do most accidents happen?)
plt.figure(figsize=(9, 4))
sns.histplot(data=df, x='Hour_of_Day', bins=24, kde=True, color='crimson', edgecolor='black')
plt.title('Accident Frequency by Time of Day (Hourly)', fontsize=14)
plt.xlabel('Hour of Day (24-Hour Clock)')
plt.ylabel('Number of Accidents')
plt.xticks(range(0, 24))
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()

# Plot 2: Identification of Accident Hotspots
plt.figure(figsize=(10, 5))
# Calculate counts for each location and plot them
location_counts = df['Location'].value_counts()
sns.barplot(x=location_counts.values, y=location_counts.index, palette='magma')
plt.title('Accident Hotspots by Location', fontsize=14)
plt.xlabel('Total Accident Count')
plt.ylabel('Intersection / Road segment')
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Plot 3: Contributing Factors (Weather vs. Road Conditions Heatmap)
plt.figure(figsize=(8, 5))
# Create a pivot/cross-tabulation of the data
factor_matrix = pd.crosstab(df['Weather'], df['Road_Condition'])
sns.heatmap(factor_matrix, annot=True, cmap='YlOrRd', fmt='d', cbar=True)
plt.title('Contributing Factors: Weather vs. Road Conditions Correlation', fontsize=14)
plt.xlabel('Road Surface Condition')
plt.ylabel('Weather Condition')
plt.tight_layout()
plt.show()
