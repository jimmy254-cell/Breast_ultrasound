import torch
from torch.utils.data import DataLoader
from unet_dataset import BUSIDataset
from unet_model import UNet
import numpy as np
import os
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet().to(device)
model_path = os.path.join("models", "unet_hybrid.pth")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

test_dataset = BUSIDataset("data_processed/test/images", "data_processed/test/masks")
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

dice_scores, psnr_scores, ssim_scores, mse_scores, mae_scores = [], [], [], [], []

def dice_coefficient(pred, target):
    intersection = (pred * target).sum()
    return (2. * intersection) / (pred.sum() + target.sum() + 1e-8)

with torch.no_grad():
    for imgs, masks in test_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        outputs = model(imgs)
        outputs_bin = (outputs > 0.5).float()

        dice_scores.append(dice_coefficient(outputs_bin, masks).item())

        outputs_np = outputs_bin.cpu().numpy().squeeze()
        masks_np = masks.cpu().numpy().squeeze()

        psnr_scores.append(psnr(masks_np, outputs_np, data_range=1.0))
        ssim_scores.append(ssim(masks_np, outputs_np, data_range=1.0))

        mse_scores.append(mean_squared_error(masks_np, outputs_np))
        mae_scores.append(mean_absolute_error(masks_np, outputs_np))

print("Average Dice:", np.mean(dice_scores))
print("Average PSNR:", np.mean(psnr_scores))
print("Average SSIM:", np.mean(ssim_scores))
print("Average MSE:", np.mean(mse_scores))
print("Average MAE:", np.mean(mae_scores))
