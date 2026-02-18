import numpy as np
import pandas as pd

np.random.seed(42)
samples = 3000

data = pd.DataFrame({
    'motor_temp': np.random.normal(75, 12, samples),
    'vibration': np.random.normal(5, 2, samples),
    'battery_voltage': np.random.normal(400, 15, samples),
    'battery_current': np.random.normal(120, 20, samples),
    'inverter_freq': np.random.normal(10000, 800, samples),
    'rpm': np.random.normal(3500, 600, samples),
})

# Fault logic (realistic thresholds)
conditions = [
    (data['motor_temp'] > 100),
    (data['battery_voltage'] < 360),
    (data['vibration'] > 10)
]

choices = [1, 2, 3]  # 1=Motor, 2=Battery, 3=Bearing

data['fault'] = np.select(conditions, choices, default=0)

data.to_csv("ev_fault_data.csv", index=False)

print("Dataset Generated Successfully!")
