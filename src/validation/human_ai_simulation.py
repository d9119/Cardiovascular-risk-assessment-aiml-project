import pandas as pd
import numpy as np

np.random.seed(42)
n_cases = 200

data = {
    "case_id": range(n_cases),
    "radiologist_only": np.random.binomial(1, 0.75, n_cases),
    "radiologist_with_ai": np.random.binomial(1, 0.82, n_cases)
}

df = pd.DataFrame(data)
df.to_csv("reports/validation/human_ai_results.csv", index=False)
print("Human–AI simulation completed.")
