import numpy as np
import os

# Load the data
data = np.load('processed/Trace_Anomaly/train_x.npy')

# Print shape and first line
print("Data shape:", data.shape)
print("\nFirst 100 lines of data:")
print(data[0])