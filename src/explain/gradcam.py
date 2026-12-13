import torch
import timm
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

LABEL_COLS = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema',
    'Enlarged Cardiomediastinum','Lung Lesion','Lung Opacity',
    'Normal','Pleural Effusion','Pneumonia','Pneumothorax'
]

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = timm.create_model(
    "resnet50",
    pretrained=False,
    num_classes=len(LABEL_COLS)
)

model.load_state_dict(
    torch.load("experiments/resnet50_2500_e3/best_model.pt", map_location=device)
)

model.to(device).eval()

# Grad-CAM target layer
target_layers = [model.layer4[-1]]

# Torchvision transform (expects PIL image)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def generate_gradcam(image_path, output_path, target_class=1):
    """
    Generate Grad-CAM heatmap for a single image.
    """

    # 1️⃣ Read image with OpenCV
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # 2️⃣ Convert BGR → RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 3️⃣ Convert NumPy → PIL (CRITICAL FIX)
    img_pil = Image.fromarray(img_rgb)

    # 4️⃣ Apply transforms
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # 5️⃣ Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(target_class)]

    grayscale_cam = cam(
        input_tensor=img_tensor,
        targets=targets
    )[0]

    # 6️⃣ Overlay heatmap on original image
    # Resize image for visualization to match CAM size
    img_vis = cv2.resize(img_rgb, (224, 224))
    img_vis = np.float32(img_vis) / 255.0

    visualization = show_cam_on_image(
        img_vis,
        grayscale_cam,
        use_rgb=True
    )


    # 7️⃣ Save result
    cv2.imwrite(
        output_path,
        cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
    )
