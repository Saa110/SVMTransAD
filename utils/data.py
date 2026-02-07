"""
Data loading utilities.
"""

import numpy as np
import os


def load_npy_dataset(folder, prefix, window_size):
    """
    Load preprocessed .npy dataset.
    
    Args:
        folder: Data directory (e.g., "processed/SMD")
        prefix: File prefix (e.g., "machine-1-1_")
        window_size: Window size for reconstruction
        
    Returns:
        train_windows, test_windows, labels, test_data
    """
    train = np.load(os.path.join(folder, f"{prefix}train.npy"))
    test = np.load(os.path.join(folder, f"{prefix}test.npy"))
    labels = np.load(os.path.join(folder, f"{prefix}labels.npy"))
    
    # Create sliding windows
    train_windows = create_sliding_windows(train, window_size)
    test_windows = create_sliding_windows(test, window_size)
    
    return train_windows, test_windows, labels, test


def create_sliding_windows(data, window_size):
    """Create sliding windows from time series data."""
    windows = []
    for i in range(len(data) - window_size + 1):
        windows.append(data[i:i+window_size])
    return np.array(windows)


def get_available_datasets(data_dir="processed"):
    """
    Get list of available datasets.
    
    Returns:
        List of (dataset_name, prefix) tuples
    """
    datasets = []
    
    if os.path.exists(os.path.join(data_dir, "SMD")):
        # SMD has multiple machines
        smd_dir = os.path.join(data_dir, "SMD")
        for file in os.listdir(smd_dir):
            if file.endsWith("_train.npy"):
                prefix = file.replace("train.npy", "")
                datasets.append(("SMD", prefix))
    
    # Add other datasets (SWaT, WADI, etc.) as needed
    
    return datasets
