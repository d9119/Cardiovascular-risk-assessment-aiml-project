import pandas as pd
import numpy as np

np.random.seed(42)
n_cases = 100
n_raters = 3

rows = []

for case_id in range(n_cases):
    for rater in range(n_raters):
        rows.append({
            "case_id": case_id,
            "rater_id": rater,
            "localization": np.random.randint(1, 4),
            "clinical_usefulness": np.random.randint(1, 4),
            "factual_accuracy": np.random.randint(1, 4),
            "trust": np.random.randint(2, 6)
        })

df = pd.DataFrame(rows)
df.to_csv("reports/explanation_quality/radiologist_scores.csv", index=False)

print("Simulated radiologist scoring completed.")

# ===============================
# STEP 4 — Inter-rater reliability
# ===============================

grouped = df.groupby("case_id")[[
    "localization",
    "clinical_usefulness",
    "factual_accuracy"
]].mean()

agreement = grouped.var().mean()

with open("reports/explanation_quality/inter_rater_agreement.txt", "w") as f:
    f.write(f"Average inter-rater variance: {agreement:.4f}\n")

print("Inter-rater agreement computed.")

