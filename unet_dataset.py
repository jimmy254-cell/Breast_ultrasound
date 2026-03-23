import os
import cv2
import torch
from pathlib import Path
from torch.utils.data import Dataset

class BUSIDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

        for path in [images_dir, masks_dir]:
            if not os.path.isdir(path):
                raise SystemExit(f"Error: {path} is missing.")

        self.valid_exts = ('.jpg', '.jpeg', '.png')
        image_files = sorted([f.name for f in Path(images_dir).iterdir() if Path(f).suffix.lower() in self.valid_exts])
            
        mask_files = sorted(
            [f for f in os.listdir(masks_dir) if f.lower().endswith(self.valid_exts)]
        )

        mask_by_stem = {}
        for mask_file in mask_files:
            stem, _ = os.path.splitext(mask_file)
            if stem.endswith("_mask"):
                stem = stem[:-5]
            mask_by_stem[stem] = mask_file

        self.samples = []
        for image_file in image_files:
            image_stem, _ = os.path.splitext(image_file)
            mask_file = mask_by_stem.get(image_stem)
            if mask_file is not None:
                self.samples.append((image_file, mask_file))

        if not self.samples:
            raise RuntimeError(
                f"No matched image/mask pairs found in {images_dir} and {masks_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_file, mask_file = self.samples[idx]
        img_path = os.path.join(self.images_dir, image_file)
        mask_path = os.path.join(self.masks_dir, mask_file)

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")

        image = image.astype("float32") / 255.0
        mask = mask.astype("float32") / 255.0

        image = torch.from_numpy(image).unsqueeze(0)  # 1x256x256
        mask = torch.from_numpy(mask).unsqueeze(0)    # 1x256x256

        if self.transform:
            image, mask = self.transform(image, mask)

        return image, mask
