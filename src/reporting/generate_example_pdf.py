import json
import os
from pdf_generator import generate_pdf

# Load one textual explanation from Phase 4
example_json = "reports/textual_explanations/study_0.json"

with open(example_json, "r") as f:
    data = json.load(f)

predictions = [
    ("Cardiomegaly", 0.87),
    ("Pulmonary Edema", 0.12)
]

heatmap_path = "reports/heatmaps/ensemble/img_0.png"

os.makedirs("reports/pdf_reports", exist_ok=True)

generate_pdf(
    output_path="reports/pdf_reports/example_report.pdf",
    patient_id="P001",
    study_id="S001",
    view="AP",
    predictions=predictions,
    explanation_text=data["explanation"],
    heatmap_path=heatmap_path,
    quality_score=0.82
)

print("PDF report generated.")
