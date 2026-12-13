import torch
import timm
import numpy as np
import cv2
from torchvision import transforms
from PIL import Image
import pandas as pd

device = "cuda" if torch.cuda.is_available() else "cpu"

model = timm.create_model("resnet50", pretrained=False, num_classes=11)
model.load_state_dict(torch.load("experiments/resnet50_2500_e3/best_model.pt", map_location=device))
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

df = pd.read_csv("data/test.csv").head(1)
img = Image.open(df.iloc[0]["image_path"]).convert("RGB")
img_tensor = transform(img).unsqueeze(0).to(device)

baseline = model(img_tensor).max().item()
heatmap = np.zeros((224,224))

for y in range(0,224,32):
    for x in range(0,224,32):
        occluded = img_tensor.clone()
        occluded[:,:,y:y+32,x:x+32] = 0
        score = model(occluded).max().item()
        heatmap[y:y+32,x:x+32] = baseline - score

heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
cv2.imwrite("reports/heatmaps/occlusion.png", np.uint8(255*heatmap))
