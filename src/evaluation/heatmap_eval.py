import cv2
import numpy as np
import os

heatmaps = os.listdir("reports/heatmaps/ensemble")
hits = 0

for h in heatmaps:
    img = cv2.imread(f"reports/heatmaps/ensemble/{h}", 0)
    y, x = np.unravel_index(np.argmax(img), img.shape)

    if 40 < x < 180 and 40 < y < 180:
        hits += 1

hit_rate = hits / len(heatmaps)

os.makedirs("reports/evaluation", exist_ok=True)
with open("reports/evaluation/hit_rate.txt", "w") as f:
    f.write(f"Hit Rate: {hit_rate:.2f}")

print("Hit Rate:", hit_rate)
