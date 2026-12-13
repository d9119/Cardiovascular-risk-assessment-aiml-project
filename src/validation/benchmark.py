import torch
import timm
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from torchvision import transforms
from PIL import Image

# ✅ SAME labels as training
LABEL_COLS = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema',
    'Enlarged Cardiomediastinum','Lung Lesion','Lung Opacity',
    'Normal','Pleural Effusion','Pneumonia','Pneumothorax'
]

# ✅ Cardiac-related labels to report
CARDIAC_LABELS = ["Cardiomegaly", "Edema"]

device = "cuda" if torch.cuda.is_available() else "cpu"

model = timm.create_model(
    "resnet50",
    pretrained=False,
    num_classes=len(LABEL_COLS)
)

state_dict = torch.load(
    "experiments/resnet50_2500_e3/best_model.pt",
    map_location=device
)

model.load_state_dict(state_dict, strict=False)


model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

df = pd.read_csv("data/test.csv")

y_true = []
y_pred = []

for _, row in df.iterrows():
    img = Image.open(row["image_path"]).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = torch.sigmoid(model(x)).cpu().numpy()[0]

    y_pred.append(out)
    y_true.append([row[c] for c in LABEL_COLS])

y_true = np.array(y_true)
y_pred = np.array(y_pred)

results = {}

for label in CARDIAC_LABELS:
    idx = LABEL_COLS.index(label)
    results[label] = {
        "AUROC": roc_auc_score(y_true[:, idx], y_pred[:, idx]),
        "AUPRC": average_precision_score(y_true[:, idx], y_pred[:, idx])
    }

pd.DataFrame(results).to_csv("reports/validation/benchmark_results.csv")
print("Benchmarking completed successfully.")
