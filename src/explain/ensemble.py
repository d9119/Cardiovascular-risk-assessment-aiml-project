import cv2
import numpy as np
import os

folders = [
    "reports/heatmaps/gradcam",
    "reports/heatmaps/gradcampp",
    "reports/heatmaps/ig"
]

os.makedirs("reports/heatmaps/ensemble", exist_ok=True)

for img_name in os.listdir(folders[0]):
    maps = []
    for f in folders:
        img = cv2.imread(os.path.join(f, img_name), 0)
        img = cv2.resize(img, (224,224))
        maps.append(img / 255.0)

    ensemble = np.mean(maps, axis=0)
    cv2.imwrite(
        f"reports/heatmaps/ensemble/{img_name}",
        np.uint8(255*ensemble)
    )
