import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split

base_path = "data/Dataset_BUSI_with_GT"
output_path = "data_processed"

if not os.path.isdir(base_path):
    raise FileNotFoundError(f"Dataset directory not found: {base_path}")

os.makedirs(output_path, exist_ok=True)

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(output_path, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_path, split, "masks"), exist_ok=True)
                
image_paths = []
mask_paths = []

for category in ["benign", "malignant"]:
    category_path = os.path.join(base_path, category)
    if not os.path.isdir(category_path):
        raise FileNotFoundError(f"Category directory not found: {category_path}")
    for f in os.listdir(category_path):
        if "_mask" not in f:
            image_paths.append(os.path.join(category_path, f))
            mask_paths.append(os.path.join(category_path, f.replace(".png", "_mask.png")))

if not image_paths:
    raise RuntimeError(f"No training images found in dataset root: {base_path}")

# Split dataset
train_imgs, temp_imgs, train_masks, temp_masks = train_test_split(
    image_paths, mask_paths, test_size=0.3, random_state=42
)
val_imgs, test_imgs, val_masks, test_masks = train_test_split(
    temp_imgs, temp_masks, test_size=0.5, random_state=42
)

splits = {
    "train": (train_imgs, train_masks),
    "val": (val_imgs, val_masks),
    "test": (test_imgs, test_masks)
}

def adaptive_log_nlm(img, h_base=10, template_size=7, search_size=21, window_size=25):
    """Apply log-domain adaptive NLM."""
    # Log transform
    img_log = np.log1p(img.astype(np.float32))
    
    # Normalize log image to 0-255 for OpenCV
    img_log_norm = cv2.normalize(img_log, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Apply NLM denoising
    denoised_log_norm = cv2.fastNlMeansDenoising(
        img_log_norm,
        None,
        h=h_base,
        templateWindowSize=template_size,
        searchWindowSize=search_size
    )
    
    denoised_log = denoised_log_norm.astype(np.float32) / 255.0 * (img_log.max() - img_log.min()) + img_log.min()
    
    denoised = np.expm1(denoised_log)
    
    return denoised

def clahe_enhance(img):
    """Apply CLAHE for contrast enhancement"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(img.astype(np.uint8))

for split, (imgs, masks) in splits.items():
    for img_path, mask_path in tqdm(zip(imgs, masks), total=len(imgs), desc=f"Processing {split}"):
        
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        img_denoised = adaptive_log_nlm(img)
        img_enhanced = clahe_enhance(img_denoised)
        
        img_norm = img_enhanced / 255.0
        mask_norm = mask / 255.0
        
        img_resized = cv2.resize(img_norm, (256, 256))
        mask_resized = cv2.resize(mask_norm, (256, 256))
        
        img_final = (img_resized * 255).astype(np.uint8)
        mask_final = (mask_resized * 255).astype(np.uint8)
        
        img_name = os.path.basename(img_path)
        mask_name = os.path.basename(mask_path)
        
        cv2.imwrite(os.path.join(output_path, split, "images", img_name), img_final)
        cv2.imwrite(os.path.join(output_path, split, "masks", mask_name), mask_final)
