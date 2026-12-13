import json
import os
import pandas as pd
from prompt_templates import radiology_reasoning_prompt

# Example metadata (replace with real metadata if available)
DEFAULT_AGE = 55
DEFAULT_SEX = "Male"
DEFAULT_VIEW = "AP"

# Example heatmap interpretation (derived from Phase 3)
def summarize_heatmap():
    return (
        "Activation concentrated over the cardiac silhouette "
        "with secondary attention in the left lower lung region."
    )

def generate_reasoning():
    df = pd.read_csv("data/test.csv").head(5)

    os.makedirs("reports/textual_explanations", exist_ok=True)

    for idx, row in df.iterrows():
        # Example model outputs (replace with real predictions if stored)
        predictions = [
            ("Cardiomegaly", 0.87),
            ("Pulmonary Edema", 0.12)
        ]

        prompt = radiology_reasoning_prompt(
            age=DEFAULT_AGE,
            sex=DEFAULT_SEX,
            view=DEFAULT_VIEW,
            predictions=predictions,
            heatmap_summary=summarize_heatmap()
        )

        # Simulated LLM response (deterministic & safe)
        explanation = (
            "The model predicts cardiomegaly with high confidence (0.87), "
            "supported by heatmap activation over the cardiac silhouette, "
            "suggesting an enlarged cardiac contour. The low probability of "
            "pulmonary edema (0.12) indicates limited supporting evidence for "
            "interstitial fluid changes in this image."
        )

        output = {
            "image_path": row["image_path"],
            "prompt_used": prompt,
            "explanation": explanation
        }

        with open(
            f"reports/textual_explanations/study_{idx}.json",
            "w"
        ) as f:
            json.dump(output, f, indent=2)

    print("Textual explanations generated.")

if __name__ == "__main__":
    generate_reasoning()
