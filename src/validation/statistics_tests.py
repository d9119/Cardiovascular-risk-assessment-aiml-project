import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.metrics import cohen_kappa_score

df = pd.read_csv("reports/validation/human_ai_results.csv")

# McNemar test
table = [[0,0],[0,0]]
for _, row in df.iterrows():
    table[row["radiologist_only"]][row["radiologist_with_ai"]] += 1

result = mcnemar(table, exact=True)

# Cohen’s Kappa
kappa = cohen_kappa_score(
    df["radiologist_only"],
    df["radiologist_with_ai"]
)

with open("reports/statistics/statistical_results.txt", "w") as f:
    f.write(f"McNemar p-value: {result.pvalue}\n")
    f.write(f"Cohen's Kappa: {kappa:.2f}\n")

print("Statistical analysis complete.")
