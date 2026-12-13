import os
import shutil
import torch
import timm

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from PIL import Image
from torchvision import transforms

from src.models.dataset import LABEL_COLS
from src.explain.gradcam import generate_gradcam
from src.reporting.pdf_generator import generate_pdf

# ----------------------------
# App setup
# ----------------------------
app = FastAPI()

app.mount("/static", StaticFiles(directory="src/webapp/static"), name="static")
templates = Jinja2Templates(directory="src/webapp/templates")

UPLOAD_DIR = "uploads"
HEATMAP_DIR = "reports/heatmaps"
PDF_DIR = "reports/pdf_reports"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(HEATMAP_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ----------------------------
# Model setup
# ----------------------------
device = "cpu"

model = timm.create_model(
    "resnet50",
    pretrained=False,
    num_classes=len(LABEL_COLS)
)

model.load_state_dict(
    torch.load(
        "experiments/resnet50_2500_e3/best_model.pt",
        map_location=device
    )
)

model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ----------------------------
# Routes
# ----------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # ----------------------------
    # Validate & save uploaded image
    # ----------------------------
    original_filename = os.path.basename(file.filename)
    ext = os.path.splitext(original_filename)[1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        return {"error": "Only JPG and PNG image files are supported."}

    safe_filename = f"upload_{os.getpid()}{ext}"
    image_path = os.path.join(UPLOAD_DIR, safe_filename)

    with open(image_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # ----------------------------
    # Model inference
    # ----------------------------
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.sigmoid(outputs)[0].cpu().numpy()

    predictions = [
        (label, float(prob))
        for label, prob in zip(LABEL_COLS, probs)
    ]

    predictions.sort(key=lambda x: x[1], reverse=True)

    # ----------------------------
    # Generate heatmap (top finding)
    # ----------------------------
    heatmap_path = os.path.join(
        HEATMAP_DIR,
        f"{safe_filename}_heatmap.png"
    )

    top_label = predictions[0][0]
    target_class = LABEL_COLS.index(top_label)

    generate_gradcam(
        image_path=image_path,
        output_path=heatmap_path,
        target_class=target_class
    )

    # ----------------------------
    # Generate PDF report
    # ----------------------------
    pdf_path = os.path.join(
        PDF_DIR,
        f"{safe_filename}_report.pdf"
    )

    generate_pdf(
        pdf_path=pdf_path,
        patient_id="DEMO",
        study_id=safe_filename,
        view="AP",
        predictions=predictions[:5],
        explanation_text=(
            f"Model suggests {top_label.lower()} based on salient regions "
            "highlighted in the heatmap. Other findings show moderate "
            "probability and should be correlated clinically."
        ),
        heatmap_path=heatmap_path,
        original_image_path=image_path,
        quality_score=0.82,
        model_version="ResNet50-v1"
    )

    # ----------------------------
    # JSON response for frontend
    # ----------------------------
    return {
        "predictions": [
            {"label": label, "probability": prob}
            for label, prob in predictions[:5]
        ],
        "pdf_path": pdf_path
    }


@app.get("/download")
def download_pdf(filename: str):

    filename = os.path.basename(filename)
    pdf_path = os.path.join(PDF_DIR, filename)

    if not os.path.exists(pdf_path):
        return {"error": "PDF not found"}

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=filename
    )
