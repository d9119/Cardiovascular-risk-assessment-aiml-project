import torch
import timm
import cv2
import os
import numpy as np
import pandas as pd
from captum.attr import IntegratedGradients
from torchvision import transforms
from PIL import Image

LABEL_COLS = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema',
    'Enlarged Cardiomediastinum','Lung Lesion','Lung Opacity',
    'Normal','Pleural Effusion','Pneumonia','Pneumothorax'
]

device = "cuda" if torch.cuda.is_available() else "cpu"

model = timm.create_model("resnet50", pretrained=False, num_classes=len(LABEL_COLS))
model.load_state_dict(torch.load("experiments/resnet50_2500_e3/best_model.pt", map_location=device))
model.eval().to(device)

ig = IntegratedGradients(model)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

df = pd.read_csv("data/test.csv").head(10)
os.makedirs("reports/heatmaps/ig", exist_ok=True)

for i, row in df.iterrows():
    img = Image.open(row["image_path"]).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        target_class = outputs.argmax(dim=1).item()

    attr = ig.attribute(img_tensor, target=target_class)

    attr = attr.squeeze().mean(0).detach().cpu().numpy()
    attr = (attr - attr.min()) / (attr.max() - attr.min() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255*attr), cv2.COLORMAP_JET)
    cv2.imwrite(f"reports/heatmaps/ig/img_{i}.png", heatmap)
