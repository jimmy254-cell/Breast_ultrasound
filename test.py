from skimage.metrics import structural_similarity as ssim
from unet_dataset import BUSIDataset
from torch.utils.data import DataLoader
from unet_model import UNet
import torch

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = UNet().to(device)

test_ds = BUSIDataset("data_processed/test/images", "data_processed/test/masks")
test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

model.eval()
dice_scores = []
for imgs, masks in test_loader:
    imgs, masks = imgs.to(device), masks.to(device)
    with torch.no_grad():
        outputs = model(imgs)
    outputs_bin = (outputs > 0.5).float()
    intersection = (outputs_bin * masks).sum()
    dice = (2. * intersection) / (outputs_bin.sum() + masks.sum() + 1e-8)
    dice_scores.append(dice.item())

print("Average Dice Score:", sum(dice_scores)/len(dice_scores))