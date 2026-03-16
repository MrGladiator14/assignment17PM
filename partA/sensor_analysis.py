import numpy as np
import pandas as pd

np.random.seed(1313)

data = np.random.uniform(
    low=[15, 20, 10],
    high=[45, 95, 100],
    size=(50, 24, 3)
)

temp_alerts = np.any(data[:, :, 0] > 40, axis=1)
humidity_alerts = np.any(data[:, :, 1] > 90, axis=1)
alert_indices = np.where(temp_alerts | humidity_alerts)[0]

daily_averages = np.mean(data, axis=1) # get the daily averages

hourly_mean_temp = np.mean(data[:, :, 0], axis=0)
hottest_hour = np.argmax(hourly_mean_temp)

battery_first_hour = data[:, 0, 2]
battery_last_hour = data[:, -1, 2]
battery_delta = battery_last_hour - battery_first_hour
critical_battery_indices = np.where(battery_delta < -50)[0]

min_vals = np.min(data, axis=(0, 1))
max_vals = np.max(data, axis=(0, 1))
normalized_data = (data - min_vals) / (max_vals - min_vals)

summary_df = pd.DataFrame(
    daily_averages,
    columns=['Avg_Temperature', 'Avg_Humidity', 'Avg_Battery']
)
summary_df.to_csv('sensor_summary.csv', index=False)

print(f"Alert sensor indices: {alert_indices.tolist()}")
print(f"Hottest hour: {hottest_hour}")
print(f"Critical Battery Drain sensor indices: {critical_battery_indices.tolist()}")
print("sensor_summary.csv created successfully")
