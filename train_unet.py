import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from unet_dataset import BUSIDataset
from unet_model import UNet
import json 
from pathlib import Path

_log_path = Path(__file__).parent / "train_log.json"
_epoch_log = []

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
train_images = os.path.join(PROJECT_ROOT, "data_processed", "train", "images")
train_masks = os.path.join(PROJECT_ROOT, "data_processed", "train", "masks")
val_images = os.path.join(PROJECT_ROOT, "data_processed", "val", "images")
val_masks = os.path.join(PROJECT_ROOT, "data_processed", "val", "masks")

train_ds = BUSIDataset(train_images, train_masks)
val_ds = BUSIDataset(val_images, val_masks)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
if len(train_loader) == 0:
    raise RuntimeError("Training loader is empty. Check processed training data.")
if len(val_loader) == 0:
    raise RuntimeError("Validation loader is empty. Check processed validation data.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 50
models_dir = os.path.join(PROJECT_ROOT, "models")
os.makedirs(models_dir, exist_ok=True)
model_path = os.path.join(models_dir, "unet_hybrid.pth")
best_model_path = os.path.join(models_dir, "unet_hybrid_best.pth")
best_val_loss = float("inf")

for epoch in range(epochs):
    model.train()
    train_loss = 0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            val_loss += loss.item()
    val_loss /= len(val_loader)
    
    print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f}")

    _epoch_log.append({"epoch": epoch + 1, "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6)})
_log_path.write_text(json.dumps(_epoch_log, indent=2))

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)
        print(f"Saved improved checkpoint to: {best_model_path}")

torch.save(model.state_dict(), model_path)
print(f"Training complete. Saved model to: {model_path}")
