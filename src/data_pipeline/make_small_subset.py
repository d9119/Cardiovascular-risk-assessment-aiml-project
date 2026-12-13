import pandas as pd
import numpy as np

# Load full CSVs (already generated)
train = pd.read_csv("data/train.csv")
val   = pd.read_csv("data/val.csv")
test  = pd.read_csv("data/test.csv")

def sample_by_patient(df, n_images):
    # Shuffle patients
    patients = df["patient_id"].unique()
    np.random.shuffle(patients)

    selected = []
    count = 0

    for pid in patients:
        rows = df[df["patient_id"] == pid]
        selected.append(rows)
        count += len(rows)
        if count >= n_images:
            break

    return pd.concat(selected).sample(frac=1).reset_index(drop=True)

# Create small subsets
train_small = sample_by_patient(train, 3000)
val_small   = sample_by_patient(val, 1000)
test_small  = sample_by_patient(test, 1000)

# Save
train_small.to_csv("data/train_small.csv", index=False)
val_small.to_csv("data/val_small.csv", index=False)
test_small.to_csv("data/test_small.csv", index=False)

print("Small subset CSVs created successfully")
