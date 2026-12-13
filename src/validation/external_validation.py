import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_csv("reports/validation/benchmark_results.csv")

print("External validation simulated using held-out test split.")
print(df)
