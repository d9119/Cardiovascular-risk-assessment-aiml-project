import pandas as pd
import os

BASE_DIR = r"D:\archive (1)"
MAX_IMAGES = 5000  # limit images for fast completion

# Load Kaggle CSV
df = pd.read_csv(os.path.join(BASE_DIR, "mimic-cxr.csv"))

# Keep ALL label columns
LABEL_COLS = [
    'Atelectasis',
    'Cardiomegaly',
    'Consolidation',
    'Edema',
    'Enlarged Cardiomediastinum',
    'Lung Lesion',
    'Lung Opacity',
    'Normal',
    'Pleural Effusion',
    'Pneumonia',
    'Pneumothorax'
]

df = df[['filename', 'split'] + LABEL_COLS]

def build_csv(split_name, out_csv):
    rows = []
    img_dir = os.path.join(BASE_DIR, split_name)
    count = 0

    for root, _, files in os.walk(img_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.png')):
                match = df[(df['filename'] == f) & (df['split'] == split_name)]
                if len(match) == 1:
                    row = [os.path.join(root, f)]
                    row.extend(match[LABEL_COLS].values[0].tolist())
                    rows.append(row)
                    count += 1

                if count >= MAX_IMAGES:
                    break

    columns = ['image_path'] + LABEL_COLS
    pd.DataFrame(rows, columns=columns).to_csv(out_csv, index=False)
    print(f"{split_name}: saved {len(rows)} images")

build_csv('train', 'data/train.csv')
build_csv('valid', 'data/val.csv')
build_csv('test', 'data/test.csv')

print("CSV generation DONE (all columns, limited images)")
