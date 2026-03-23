import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

base_path = "data/Dataset_BUSI_with_GT"
if not os.path.isdir(base_path):
    raise FileNotFoundError(f"Dataset directory not found: {base_path}")

print("Dataset Overview:")

for category in os.listdir(base_path):
    category_path = os.path.join(base_path, category)
    
    if os.path.isdir(category_path):  
        print(category, "->", len(os.listdir(category_path)))


benign_path = os.path.join(base_path, "benign")
if not os.path.isdir(benign_path):
    raise FileNotFoundError(f"Benign directory not found: {benign_path}")

files = [f for f in os.listdir(benign_path) if "_mask" not in f]
if not files:
    raise RuntimeError(f"No benign images found in: {benign_path}")

sample = files[0]

img = cv2.imread(os.path.join(benign_path, sample), cv2.IMREAD_GRAYSCALE)
mask = cv2.imread(os.path.join(benign_path, sample.replace(".png", "_mask.png")), cv2.IMREAD_GRAYSCALE)
if img is None:
    raise RuntimeError(f"Failed to read sample image: {sample}")
if mask is None:
    raise RuntimeError(f"Failed to read sample mask for: {sample}")

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(img, cmap="gray")
plt.title("Ultrasound Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(mask, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.show()

def local_stats(image, window_size=25):
    """Compute local mean and variance in sliding windows."""
    h, w = image.shape
    means = []
    variances = []
    
    for i in range(0, h - window_size + 1, window_size):
        for j in range(0, w - window_size + 1, window_size):
            patch = image[i:i+window_size, j:j+window_size]
            means.append(np.mean(patch))
            variances.append(np.var(patch))
    
    return np.array(means), np.array(variances)

sample_image_path = os.path.join(base_path, "benign", files[0])
img = cv2.imread(sample_image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise RuntimeError(f"Failed to read image for speckle analysis: {sample_image_path}")

means, variances = local_stats(img)

ratio = variances / (means**2 + 1e-8)

print("\nSpeckle Noise Analysis:")
print("Average variance / mean^2 ratio:", np.mean(ratio))

log_img = np.log1p(img.astype(np.float32))

plt.imshow(log_img, cmap='gray')
plt.title("Log Domain Image")
plt.axis("off")
plt.show()

# Convert log image to uint8 for OpenCV NLM, then map back to log domain.
log_min, log_max = log_img.min(), log_img.max()
log_img_norm = cv2.normalize(log_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

denoised_log = cv2.fastNlMeansDenoising(
    log_img_norm,
    None, 
    h=10, 
    templateWindowSize=7, 
    searchWindowSize=21
)

denoised_log = denoised_log.astype(np.float32) / 255.0 * (log_max - log_min) + log_min
denoised_img = np.expm1(denoised_log)
denoised_img = np.clip(denoised_img, 0, 255).astype(np.uint8)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(denoised_img, cmap='gray')
plt.title("Log-Domain NLM Denoised")
plt.axis("off")
plt.show()

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

print("PSNR:", psnr(img, denoised_img.astype(np.uint8)))
print("SSIM:", ssim(img, denoised_img.astype(np.uint8)))
