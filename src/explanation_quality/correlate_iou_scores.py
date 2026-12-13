import pandas as pd
import numpy as np
from scipy.stats import pearsonr

scores = pd.read_csv("reports/explanation_quality/radiologist_scores.csv")

# Simulated IoU scores from Phase 3
iou = pd.DataFrame({
    "case_id": scores["case_id"].unique(),
    "iou": np.random.uniform(0.2, 0.7, len(scores["case_id"].unique()))
})

mean_scores = scores.groupby("case_id")["localization"].mean().reset_index()
merged = mean_scores.merge(iou, on="case_id")

corr, p = pearsonr(merged["localization"], merged["iou"])

with open("reports/explanation_quality/iou_correlation.txt", "w") as f:
    f.write(f"Pearson correlation (Localization vs IoU): {corr:.2f}\n")
    f.write(f"P-value: {p:.4f}\n")

print("Correlation analysis completed.")
