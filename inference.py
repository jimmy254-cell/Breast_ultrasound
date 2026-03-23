import torch
from unet_model import UNet
import cv2
import os
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model_path = BASE_DIR / "models" / "unet_hybrid.pth"
data_path = BASE_DIR / "data"

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(in_ch=1, out_ch=1)
model_path = os.path.join(PROJECT_ROOT, "models", "unet_hybrid.pth")
best_model_path = os.path.join(PROJECT_ROOT, "models", "unet_hybrid_best.pth")
if os.path.exists(best_model_path):
    model_path = best_model_path
if not os.path.isfile(model_path):
    raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

state_dict = torch.load(model_path, map_location=device)
if any(k.startswith("module.") for k in state_dict.keys()):
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
model.load_state_dict(state_dict)
model.to(device)
model.eval()

input_dir = os.path.join(PROJECT_ROOT, "data_processed", "test", "images")
if not os.path.isdir(input_dir):
    raise FileNotFoundError(f"Input directory not found: {input_dir}")

output_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(output_dir, exist_ok=True)

num_saved = 0
for img_name in sorted(os.listdir(input_dir)):
    if not img_name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
        continue

    img_path = os.path.join(input_dir, img_name)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Skipping unreadable image: {img_path}")
        continue

    original_h, original_w = img.shape[:2]
    img_resized = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_tensor)
        pred_mask = (pred > 0.5).float().squeeze().cpu().numpy() * 255.0

    pred_mask = pred_mask.astype(np.uint8)
    pred_mask = cv2.resize(pred_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    output_path = os.path.join(output_dir, img_name)
    ok = cv2.imwrite(output_path, pred_mask)
    if ok:
        num_saved += 1
    else:
        print(f"Failed to write output: {output_path}")

if num_saved == 0:
    raise RuntimeError(f"No predictions were saved. Check input images in: {input_dir}")

print(f"Inference complete. Saved {num_saved} predictions to: {output_dir}")
