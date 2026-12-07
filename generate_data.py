import os
import csv
import numpy as np

DATASET_DIR = "dataset"
NUM_SIGNALS = 200
SAMPLES_PER_SIGNAL = 5000

os.makedirs(DATASET_DIR, exist_ok=True)

print("Generating signal dataset...")
np.random.seed(42)

for i in range(NUM_SIGNALS):
    t = np.linspace(0, 1, SAMPLES_PER_SIGNAL)
    signal = np.sin(2 * np.pi * 10 * t)
    noise = np.random.normal(0, 0.3, SAMPLES_PER_SIGNAL)
    noisy_signal = signal + noise

    filename = os.path.join(DATASET_DIR, f"signal_{i + 1}.csv")

    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        for value in noisy_signal:
            writer.writerow([value])

print("Dataset generation completed!")
print("Total signals:", NUM_SIGNALS)
print("Samples per signal:", SAMPLES_PER_SIGNAL)
print("Total samples:", NUM_SIGNALS * SAMPLES_PER_SIGNAL)
