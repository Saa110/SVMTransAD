import numpy as np

# Load the label files for SMD
train_labels = np.load('processed/SMD/machine-1-1_train.npy')
test_labels = np.load('processed/SMD/machine-1-1_test.npy')
labels = np.load('processed/SMD/machine-1-1_labels.npy')

print("SMD Dataset Analysis:")
print("=" * 50)
print("Train data shape:", train_labels.shape)
print("Test data shape:", test_labels.shape)
print("Labels shape:", labels.shape)
print("\nTrain data unique values:", np.unique(train_labels))
print("Test data unique values:", np.unique(test_labels))
print("Labels unique values:", np.unique(labels))
print("\nTrain data sum (anomalies):", np.sum(train_labels))
print("Test data sum (anomalies):", np.sum(test_labels))
print("Labels sum (anomalies):", np.sum(labels))

# Check if train and test data are identical
if np.array_equal(train_labels, test_labels):
    print("\nWARNING: Train and test data are identical!")
else:
    print("\nTrain and test data are different (as expected)")

# Check if labels match test data shape
if labels.shape == test_labels.shape:
    print("Labels shape matches test data shape")
else:
    print("WARNING: Labels shape doesn't match test data shape") 