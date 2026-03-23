

## Table of Contents
0. [How to Read This README (and What “Done” Looks Like)](#0-how-to-read-this-readme-and-what-done-looks-like)
1. [Executive Summary](#1-executive-summary)
2. [Clinical and Technical Motivation](#2-clinical-and-technical-motivation)
3. [Project Goals and Scope](#3-project-goals-and-scope)
4. [Repository Structure and Design Rationale](#4-repository-structure-and-design-rationale)
5. [Data Description: BUSI Dataset](#5-data-description-busi-dataset)
6. [Data Preparation and Preprocessing Pipeline](#6-data-preparation-and-preprocessing-pipeline)
7. [Dataset Class and Data Loading](#7-dataset-class-and-data-loading)
8. [Model Architecture: U-Net Variant](#8-model-architecture-u-net-variant)
9. [Training Procedure and Optimization Strategy](#9-training-procedure-and-optimization-strategy)
10. [Evaluation Protocol and Metrics](#10-evaluation-protocol-and-metrics)
11. [Inference Workflow and Result Generation](#11-inference-workflow-and-result-generation)
12. [Reproducibility, Determinism, and Experiment Control](#12-reproducibility-determinism-and-experiment-control)
13. [How to Run the Project End-to-End](#13-how-to-run-the-project-end-to-end)
14. [Interpretation of Outputs and Model Behavior](#14-interpretation-of-outputs-and-model-behavior)
15. [Current Limitations and Risk Analysis](#15-current-limitations-and-risk-analysis)
16. [Recommended Improvements and Future Work](#16-recommended-improvements-and-future-work)
17. [Troubleshooting Guide](#17-troubleshooting-guide)
18. [Code-Level Documentation by File](#18-code-level-documentation-by-file)
19. [Ethical, Clinical, and Academic Notes](#19-ethical-clinical-and-academic-notes)
20. [Conclusion](#20-conclusion)
21. [FAQ: The Questions People Actually Ask](#21-faq-the-questions-people-actually-ask)
22. [Glossary (Short, Practical Definitions)](#22-glossary-short-practical-definitions)
23. [Appendix A: Adapting This Repo to Your Own Data](#23-appendix-a-adapting-this-repo-to-your-own-data)
24. [Appendix B: “If I Had One More Week…” Experiments](#24-appendix-b-if-i-had-one-more-week-experiments)
25. [Appendix C: Suggested Reporting Checklist](#25-appendix-c-suggested-reporting-checklist)
26. [Appendix D: Citation, Attribution, and Project Conventions](#26-appendix-d-citation-attribution-and-project-conventions)

---

## 0. How to Read This README (and What “Done” Looks Like)

This documentation explains *what to run*, *what you should expect to see*, and *why the code is written the way it is*.

If you’re skimming:

- If you just want results fast, read **Section 13** and run the scripts in order.
- If you’re debugging, jump to **Section 17**.
- If you’re writing a report, **Sections 14–16** plus **Appendix C** are the “talk about it like a human” parts.

### 0.1 What “Done” Looks Like

At the end of a clean end-to-end run, you should have:

- `data_processed/` populated with `train/`, `val/`, `test/` splits containing `images/` and `masks/`.
- `models/` containing at least `unet_hybrid.pth` (and often `unet_hybrid_best.pth` if validation loss improves).
- `results/` containing predicted mask images for the test split (same filenames as inputs).
- A console readout from `evaluate.py` with average Dice and other metrics (exact values vary per run/hardware).

### 0.2 What This Project Is (and Isn’t)

This is a **baseline segmentation pipeline**:

- It is *not* a clinical tool.
- It is *not* a “push button, publish a paper” system.
- It *is* a solid, readable foundation for a coursework submission, a reproducible class project, or a first pass before more serious experimentation.

### 0.3 A Friendly Note About Ultrasound

Ultrasound images can look “messy” even when nothing is wrong. Speckle, shadowing, and low contrast are normal. If your predicted masks look imperfect, that’s not you failing—it’s the domain reminding you that it’s hard.

---

## 1. Executive Summary

This project implements a complete deep-learning pipeline for **lesion segmentation in breast ultrasound images** using a custom **U-Net** model in PyTorch. The end-to-end workflow includes:

1. Raw data exploration and quality checks.
2. Hybrid image preprocessing (log-domain denoising + CLAHE + resizing).
3. Model training for binary segmentation.
4. Quantitative evaluation on held-out test data.
5. Inference and storage of predicted lesion masks.

The codebase is structured as a reproducible academic project and is centered around the BUSI (Breast Ultrasound Images) dataset format. The segmentation task is binary: for each grayscale ultrasound image, the model predicts a single-channel mask where lesion pixels are separated from background pixels.

This documentation explains not only how to run the system, but also the rationale behind each implementation choice, current constraints, and concrete options for extending this work toward publication-grade or clinical-grade experimentation.

---

## 2. Clinical and Technical Motivation

Breast ultrasound is widely used in breast lesion assessment, especially for dense breast tissue where mammography may be less sensitive. Manual contouring of lesions by radiologists can be time-consuming and subject to inter-observer variability. Automated segmentation offers:

- Faster preliminary delineation of suspicious regions.
- Better standardization for downstream feature extraction.
- Potential support for clinical decision pipelines.

From a machine learning perspective, ultrasound segmentation is challenging because images are affected by:

- Speckle noise.
- Low contrast between lesion and surrounding tissue.
- Variable lesion morphology and boundaries.
- Class imbalance between lesion region and background.

The U-Net family is a strong baseline for biomedical segmentation because skip connections preserve spatial detail while the encoder captures context. This project combines U-Net with a preprocessing pipeline tailored to ultrasound noise and contrast limitations.

### 2.1 The “Why This Pipeline?” Story (In Plain Language)

If you’ve ever tried to train a segmentation model on raw ultrasound, you’ve probably had the same experience:

- some images look crisp, others look like fog,
- the lesion boundary might be obvious to a human but subtle to a network,
- and the mask can be a tiny fraction of the pixels.

So this repo makes a pragmatic bet:

1. **Reduce noise in a way that respects ultrasound’s multiplicative speckle** (log-domain denoising).
2. **Boost local contrast** so the network sees boundary cues earlier (CLAHE).
3. **Standardize resolution** so training is simple and stable (256×256).
4. Train a **classic U-Net** because it’s interpretable, fast to iterate on, and easy to extend.

You can disagree with these choices (research is allowed to be opinionated), but they’re coherent, and the code keeps them explicit.

---

## 3. Project Goals and Scope

### 3.1 Primary Goal

Build a reproducible baseline pipeline that can train and evaluate a lesion segmentation model on BUSI-style data.

### 3.2 Secondary Goals

- Demonstrate data cleaning and enhancement suitable for ultrasound.
- Produce consistent train/validation/test splits.
- Report segmentation and reconstruction-style metrics.
- Export per-image predicted masks for visual analysis.

### 3.3 Scope Boundaries

In the current implementation:

- Only `benign` and `malignant` subsets are used for segmentation training.
- `normal` cases are excluded.
- Task is **binary segmentation**, not classification.
- Training objective uses `BCELoss` with sigmoid output.
- No advanced augmentation or hyperparameter search is included.

---

## 4. Repository Structure and Design Rationale

Project root (main functional files):

```text
breast_ultrasound_project/
  Dashboard/               # React + Vite dashboard (frontend)
  data/
    Dataset_BUSI_with_GT/
      benign/
      malignant/
      normal/
  data_processed/
    train/images, train/masks
    val/images, val/masks
    test/images, test/masks
  models/
    unet_hybrid.pth
    unet_hybrid_best.pth
  results/
  exploration.py
  preprocessing.py
  unet_dataset.py
  unet_model.py
  train_unet.py
  evaluate.py
  dashboard_api.py         # FastAPI backend for the dashboard
  inference.py
  test.py
  train_log.json           # optional: written by train_unet.py for dashboard charts
  requirements.txt
  README.md
```

### 4.1 Pipeline Dependency Graph

1. `exploration.py` inspects raw data and validates assumptions.
2. `preprocessing.py` creates `data_processed/` train-val-test splits.
3. `train_unet.py` consumes processed data and saves model checkpoints.
4. `evaluate.py` measures test metrics from a trained checkpoint.
5. `inference.py` runs forward passes and saves predicted mask images.
6. (Optional) `dashboard_api.py` + `Dashboard/` provide a UI to browse results and metrics.

### 4.2 Separation of Concerns

- Data formatting logic is kept separate from model definition.
- Model architecture is isolated in `unet_model.py`.
- Training and inference are separate scripts to support independent workflows.
- Evaluation metrics are in `evaluate.py` for clean reporting.

This modular layout is appropriate for coursework and can be upgraded to a package-style design in future revisions.

### 4.3 “Golden Path” Script Map (What You Run, In Order)

If this is your first time touching the repo, here’s the mental model:

1. `exploration.py` answers: *“Do I actually have the data I think I have?”*
2. `preprocessing.py` answers: *“Can I turn that raw data into consistent tensors on disk?”*
3. `train_unet.py` answers: *“Can I fit a model without it crashing or silently misreading masks?”*
4. `evaluate.py` answers: *“How does it do on held-out images, numerically?”*
5. `inference.py` answers: *“Can I export predictions I can look at and sanity-check?”*

That’s it. No magic frameworks, no hidden config systems—just a straightforward path you can trace.

---

## 5. Data Description: BUSI Dataset

### 5.1 Dataset Location and Expected Format

Raw dataset is expected at:

```text
data/Dataset_BUSI_with_GT/
```

Each category folder contains grayscale ultrasound images and corresponding binary masks:

- Image file: `example.png`
- Mask file: `example_mask.png`

### 5.2 Categories

The BUSI root typically contains:

- `benign`
- `malignant`
- `normal`

In this project version, preprocessing explicitly iterates only through:

- `benign`
- `malignant`

so the segmentation dataset focuses on lesion-containing cases.

### 5.3 Processed Split Counts (Current Local State)

From the generated `data_processed` directories:

- Train: 452 image/mask pairs
- Validation: 97 image/mask pairs
- Test: 98 image/mask pairs

These counts are consistent with a 70/15/15 partition over the selected benign + malignant set.

### 5.4 Data Integrity Expectations

For correct operation:

- Every image must have a matching `_mask` file.
- Filenames must remain BUSI-style.
- Images and masks should be readable by OpenCV as grayscale.

Missing or unreadable files will break preprocessing/training.

---

## 6. Data Preparation and Preprocessing Pipeline

`preprocessing.py` is the central script for transforming raw BUSI samples into model-ready tensors stored on disk.

### 6.1 Split Strategy

The script uses two-stage splitting with `train_test_split` and `random_state=42`:

1. Split all data into train (70%) and temporary (30%).
2. Split temporary into validation (15%) and test (15%).

This gives deterministic split membership as long as source files and ordering remain unchanged.

### 6.1.1 A Note on “Deterministic” Splits (and When It Breaks)

The split is deterministic given the list of files. If you:

- add/remove images,
- rename files,
- or the OS returns directory listings in a different order,

then membership can change. That’s normal. If you care about strict reproducibility across machines, consider writing a split manifest (CSV/JSON) once and reusing it.

### 6.2 Processing Steps per Image

For each image-mask pair, the following sequence is applied:

1. Load grayscale image and mask via OpenCV.
2. Apply adaptive log-domain NLM denoising to image.
3. Apply CLAHE contrast enhancement to denoised image.
4. Normalize image and mask to `[0, 1]`.
5. Resize both image and mask to `256 x 256`.
6. Convert back to `uint8` (`0-255`) and save to processed split folders.

### 6.3 Log-Domain NLM Denoising

The function `adaptive_log_nlm` performs:

- `log1p` transform to stabilize multiplicative noise behavior.
- normalization to `uint8` for OpenCV NLM.
- non-local means denoising (`fastNlMeansDenoising`).
- inverse mapping and `expm1` transform back to intensity domain.

Why this matters for ultrasound:

- Ultrasound often contains speckle-like multiplicative noise.
- Log transform can make noise behavior more tractable for denoising.
- NLM leverages patch similarity to suppress noise while preserving structures.

### 6.4 CLAHE Enhancement

`clahe_enhance` uses:

- `clipLimit=2.0`
- `tileGridSize=(8, 8)`

CLAHE improves local contrast, helping lesion boundaries become more distinguishable for segmentation.

### 6.5 Resize Policy

Both image and mask are resized to fixed resolution `256x256`.

Benefits:

- Uniform tensor sizes for batching.
- Reduced compute compared to larger resolutions.

Risks:

- Potential distortion of very small lesion boundaries.
- Interpolation artifacts in mask edges.

For strict mask geometry preservation, nearest-neighbor interpolation for masks is often preferred explicitly.

### 6.6 Practical Checks After Preprocessing (Highly Recommended)

After running `preprocessing.py`, do two quick sanity checks:

1. **Count check**: each split should have the same number of images and masks.
2. **Spot check**: open a few processed masks and confirm they still look binary (mostly black/white).

This repo doesn’t include an automated visualization script for processed outputs yet, but you can quickly inspect files in `data_processed/*/images` and `data_processed/*/masks`. If you see “gray-ish” masks everywhere, you may be suffering from interpolation artifacts (common when resizing masks with default interpolation).

---

## 7. Dataset Class and Data Loading

`unet_dataset.py` defines `BUSIDataset`, a custom `torch.utils.data.Dataset` implementation.

### 7.1 Pairing Logic

- Lists image files and mask files in their directories.
- Builds a map from image stem to corresponding mask stem.
- Accepts mask names ending in `_mask` and aligns to base stem.
- Produces `self.samples` only for valid image/mask pairs.

This protects training from silent misalignment.

### 7.2 Tensor Formatting

For each sample:

- Read image and mask in grayscale.
- Convert each to `float32` in `[0, 1]`.
- Add channel dimension using `unsqueeze(0)`.

Final shape per sample:

- Image: `[1, 256, 256]`
- Mask: `[1, 256, 256]`

### 7.2.1 Why Channel-First Matters (A Common Beginner Trap)

PyTorch convolution layers expect tensors shaped like:

- `[batch, channels, height, width]`

Since the inputs here are grayscale, `channels=1`. That’s why the dataset returns `1×256×256` per sample and the `DataLoader` stacks to `B×1×256×256`.

If you ever adapt this repo to RGB or multi-channel inputs (e.g., adding a second channel for a filtered image), this is the part you’ll modify.

### 7.3 Data Validation

The class raises clear errors for:

- Missing image directory.
- Missing mask directory.
- Unreadable files.
- No matched pairs.

This fail-fast behavior is good engineering practice for data pipelines.

### 7.4 DataLoader Usage

In `train_unet.py`:

- Train loader: `batch_size=8`, `shuffle=True`
- Validation loader: `batch_size=8`, `shuffle=False`

In `evaluate.py`:

- Test loader: `batch_size=1`, `shuffle=False`

In `inference.py`:

- Manual directory iteration is used instead of DataLoader.

---

## 8. Model Architecture: U-Net Variant

`unet_model.py` defines two modules:

- `DoubleConv`
- `UNet`

### 8.1 DoubleConv Block

Each block performs:

1. `Conv2d(3x3, padding=1)`
2. `BatchNorm2d`
3. `ReLU(inplace=True)`
4. `Conv2d(3x3, padding=1)`
5. `BatchNorm2d`
6. `ReLU(inplace=True)`

This is a standard and stable feature extractor unit.

### 8.2 Encoder Path

Channel progression:

- Input channel: 1 (grayscale)
- Down block 1: 64
- Down block 2: 128
- Down block 3: 256
- Bottleneck block: 512

Downsampling uses `MaxPool2d(2)` between blocks.

### 8.3 Decoder Path

Upsampling is hybrid:

- First upsample: `ConvTranspose2d(512 -> 256)`
- Later upsampling steps: `nn.functional.interpolate(scale_factor=2)`

Skip connections concatenate encoder activations with decoder features:

- Bottleneck upsample with `conv3`
- Next with `conv2`
- Next with `conv1`

Decoder channel reductions:

- `DoubleConv(512 -> 256)`
- `DoubleConv(384 -> 128)`
- `DoubleConv(192 -> 64)`

Final layer:

- `Conv2d(64 -> 1, kernel=1)`
- `sigmoid` activation for per-pixel probability.

### 8.4 Architectural Notes

Strengths:

- Classic U-Net topology with skip connections.
- BatchNorm improves training stability.
- Suitable baseline complexity for medium-size medical datasets.

Potential refinements:

- Consistent learned upsampling (all transposed conv) or explicit bilinear policy.
- Dice-based losses for class imbalance.
- Attention gates or residual blocks for boundary quality.

### 8.5 What the Model Outputs (Interpret It Like This)

For each pixel, the network outputs a number in `[0, 1]` after sigmoid:

- close to **1** means “this looks like lesion”
- close to **0** means “this looks like background”

When we threshold at `0.5`, we convert that probability map into a hard binary mask.

If you’re doing qualitative review, it’s often helpful to look at the *probability maps* (before thresholding) as well, because they show uncertainty around boundaries. This repo currently saves thresholded masks in `inference.py`, but exporting probability maps is an easy extension.

---

## 9. Training Procedure and Optimization Strategy

`train_unet.py` controls optimization and checkpointing.

### 9.1 Device Selection

Training device is selected automatically:

- CUDA GPU if available.
- CPU otherwise.

### 9.2 Current Hyperparameters

- Epochs: `50`
- Batch size: `8`
- Optimizer: `Adam`
- Learning rate: `0.001`
- Loss function: `BCELoss`

### 9.3 Loss Function Choice

`BCELoss` with sigmoid output treats segmentation as independent Bernoulli pixel predictions.

Advantages:

- Simple and stable.
- Easy to interpret.

Limitations in segmentation:

- Can underweight small foreground lesions relative to background.
- Dice loss or BCE+Dice often improves overlap performance.

### 9.4 Training Loop Flow

Per epoch:

1. Set model to train mode.
2. Iterate through training batches.
3. Forward pass.
4. Compute loss.
5. Backpropagation.
6. Optimizer step.
7. Compute average train loss.
8. Switch to eval mode.
9. Compute average validation loss without gradients.
10. Print epoch summary.
11. Save best model if validation loss improves.

### 9.5 Checkpointing Policy

- Always save final epoch weights to:
  - `models/unet_hybrid.pth`
- Save best validation-loss weights to:
  - `models/unet_hybrid_best.pth`

This allows consistent inference from either final or best checkpoint.

### 9.6 A Human Way to Read the Loss Curve

If you watch the printed losses and want a simple interpretation:

- **Train loss down, val loss down**: you’re learning something general (good).
- **Train loss down, val loss flat**: you might be saturating; try more data augmentation or a learning-rate schedule.
- **Train loss down, val loss up**: classic overfitting; try early stopping, augmentation, or smaller capacity.
- **Both flat**: something is wrong (data, normalization, learning rate too small, model not receiving gradients, empty masks).

Loss is a proxy, not the truth. That’s why we still evaluate Dice on the test split.

---

## 10. Evaluation Protocol and Metrics

`evaluate.py` loads a trained model and computes average metrics across the test split.

### 10.1 Loaded Checkpoint

Current evaluation script loads:

- `models/unet_hybrid.pth`

(If you want best-checkpoint evaluation by default, switch to `unet_hybrid_best.pth` explicitly.)

### 10.2 Thresholding

Predicted probabilities are binarized using:

- Threshold = `0.5`

### 10.3 Implemented Metrics

1. **Dice coefficient**
   - Measures overlap between predicted and ground-truth masks.
   - Formula in code: `2*intersection / (sum_pred + sum_true + eps)`.

2. **PSNR**
   - Peak signal-to-noise ratio between binary masks.
   - Included as a reconstruction similarity indicator.

3. **SSIM**
   - Structural similarity index between predicted and true masks.

4. **MSE**
   - Mean squared error between masks.

5. **MAE**
   - Mean absolute error between masks.

### 10.4 Metric Interpretation Guidance

For segmentation quality:

- Dice is usually the primary overlap metric.
- IoU/Jaccard is also recommended for reporting.
- PSNR/SSIM are less common in segmentation papers but can still provide auxiliary structural information.

### 10.5 A Note on PSNR/SSIM Here

PSNR and SSIM are traditionally used for *image similarity* (e.g., denoising or super-resolution). Using them on binary masks is unconventional, but it can still tell you:

- whether your predicted mask structure roughly matches the ground truth,
- and whether you’re producing wildly noisy masks.

If you’re writing a report, it’s totally fair to say: *“We report PSNR/SSIM as auxiliary structural similarity measures, but Dice is the primary segmentation metric.”*

---

## 11. Inference Workflow and Result Generation

`inference.py` runs prediction on processed test images and writes masks to `results/`.

### 11.1 Checkpoint Selection

The script prefers best checkpoint when available:

1. Try `models/unet_hybrid_best.pth`.
2. Fallback to `models/unet_hybrid.pth`.

### 11.2 Input and Output

- Input directory: `data_processed/test/images`
- Output directory: `results/`

For each image:

1. Load grayscale image.
2. Save original dimensions.
3. Resize to `256x256` for model input.
4. Normalize to `[0,1]` and convert to tensor.
5. Predict mask and threshold at 0.5.
6. Convert to `uint8` mask (`0` or `255`).
7. Resize mask back to original image dimensions.
8. Save to output directory with same filename.

### 11.3 Robustness Features

- Supports multiple image extensions.
- Handles DataParallel `module.` checkpoint prefixes.
- Raises error if no predictions are successfully written.

### 11.4 How to Visually Sanity-Check Inference (Quick and Honest)

The fastest sanity check is not a metric—it’s your eyes:

1. Pick a handful of test images in `data_processed/test/images`.
2. Find the corresponding ground-truth masks in `data_processed/test/masks`.
3. Compare them to `results/<same_name>.png`.

Look for:

- masks that are entirely black (model predicts “no lesion” everywhere),
- masks that are almost entirely white (model predicts “lesion” everywhere),
- “salt and pepper” speckle in the prediction (often means thresholding is too harsh or the model is unstable),
- systematically shifted masks (often means a preprocessing mismatch or an indexing/resize issue).

---

## 12. Reproducibility, Determinism, and Experiment Control

### 12.1 What Is Deterministic Currently

- Train/validation/test split via fixed `random_state=42`.

### 12.2 What Is Not Fully Controlled Yet

- PyTorch random seeds are not set in training script.
- cuDNN determinism flags are not set.
- DataLoader worker-level seed logic is not configured.

As a result, repeated training runs may produce different learned weights and slightly different metrics.

### 12.3 Recommended Reproducibility Additions

Add at the beginning of training:

```python
import random
import numpy as np
import torch

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

Also log:

- Exact package versions.
- Runtime device details.
- Checkpoint hash or timestamp.
- Dataset split manifest.

### 12.4 Reproducibility vs. Real Life

In research, there’s a difference between:

- **reproducible code** (someone else can run it end-to-end),
- **deterministic training** (bit-for-bit identical results),
- **replicable findings** (similar outcomes across reruns/seeds).

This repo is already in the first category and points you toward the second. For serious claims, you want the third: multiple seeds, confidence intervals, and honest reporting.

---

## 13. How to Run the Project End-to-End

### 13.1 Environment Setup

Use Python 3.11:

```bash
cd /Users/jimmy/breast_ultrasound_project
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 13.2 Verify Dataset Placement

Ensure this exists:

```text
data/Dataset_BUSI_with_GT/
```

with BUSI subfolders and image/mask files.

### 13.3 Recommended Execution Order

1. Explore:

```bash
python exploration.py
```

2. Preprocess:

```bash
python preprocessing.py
```

3. Train:

```bash
python train_unet.py
```

4. Evaluate:

```bash
python evaluate.py
```

5. Infer and export masks:

```bash
python inference.py
```

### 13.4 One-Line Quick Run Sequence

```bash
python preprocessing.py && python train_unet.py && python evaluate.py && python inference.py
```

### 13.5 What Each Step Produces (Artifacts Checklist)

- After `python exploration.py`:
  - Matplotlib windows/figures (depending on environment)
  - printed dataset counts / basic diagnostics
- After `python preprocessing.py`:
  - `data_processed/train/images/*.png`, `data_processed/train/masks/*.png`
  - `data_processed/val/...`
  - `data_processed/test/...`
- After `python train_unet.py`:
  - `models/unet_hybrid.pth`
  - `models/unet_hybrid_best.pth` (only if validation loss improves at least once)
- After `python evaluate.py`:
  - printed averages for Dice/PSNR/SSIM/MSE/MAE
- After `python inference.py`:
  - `results/*.png` predicted masks

### 13.6 Tips for Faster Iteration

If you’re debugging the pipeline (not doing a final training run):

- Reduce `epochs` in `train_unet.py` to something small like 2–5.
- Run on a subset of data (e.g., copy 20 images/masks into a temporary folder).
- Confirm end-to-end correctness first, then scale up.

### 13.7 Optional: Run the Dashboard (UI)

The dashboard is a small **React + Vite** frontend in `Dashboard/` and a **FastAPI** backend in `dashboard_api.py`.

1. Start the API (from project root, with your Python venv activated):

```bash
uvicorn dashboard_api:app --reload --port 8000
```

2. Start the frontend (in a separate terminal):

```bash
cd Dashboard
npm install
npm run dev
```

Notes:
- The UI is most useful after you’ve already run `preprocessing.py`, `train_unet.py`, and `inference.py` (so `data_processed/`, `models/`, and `results/` exist).
- `dashboard_api.py` serves metrics by comparing `results/` against `data_processed/test/masks/`.

---

## 14. Interpretation of Outputs and Model Behavior

### 14.1 During Training

`train_unet.py` prints epoch-level:

- Average training loss.
- Average validation loss.

Expected behavior:

- Train loss should generally decrease.
- Validation loss should decrease early and then plateau.

Potential warning signs:

- Validation loss rising while train loss falls: overfitting.
- Loss not changing: learning issue (data/normalization/lr problem).

### 14.2 During Evaluation

`evaluate.py` prints mean values for Dice, PSNR, SSIM, MSE, MAE.

Use Dice as primary segmentation quality indicator. If Dice is low but SSIM/PSNR look moderate, the model may be capturing structure but failing precise boundary overlap.

### 14.3 During Inference

`inference.py` reports number of prediction files saved. Inspect `results/` side-by-side with ground truth masks to evaluate:

- Boundary sharpness.
- False positives in noisy tissue.
- Missed lesions (false negatives).

### 14.4 Qualitative Analysis Recommendations

For academic reporting, include:

- Best-case examples.
- Typical-case examples.
- Failure-case examples.

and discuss likely reasons for each behavior.

### 14.5 Common Failure Modes (What They Usually Mean)

1. **Prediction is empty (all black)**:
   - threshold too high for your model’s calibration,
   - the model collapsed to predicting background (class imbalance),
   - masks are near-empty or inconsistent after preprocessing.

2. **Prediction is huge (almost all white)**:
   - training instability or data normalization mismatch,
   - a bug in how masks are loaded/scaled,
   - the model learned a trivial “always lesion” shortcut (rare here, but possible).

3. **Prediction looks like a blurry blob**:
   - resizing down to 256×256 may be removing detail,
   - BCE loss can encourage smooth probabilities rather than crisp boundaries,
   - you might need augmentation or a loss that rewards overlap (Dice).

4. **Boundary is consistently offset**:
   - inconsistent resizing policies between train and inference,
   - a mismatch between how image/mask pairs are aligned or named.

This section is here because these problems are common—and seeing them doesn’t mean your whole project is broken. It means you now know where to look.

---

## 15. Current Limitations and Risk Analysis

### 15.1 Data-Related Limitations

- Excluding `normal` class reduces dataset diversity.
- No explicit handling of potential class imbalance between benign and malignant lesion masks.
- No augmentation, which may reduce generalization.

### 15.2 Modeling Limitations

- BCE-only objective may not optimize overlap as strongly as Dice-based losses.
- No learning-rate scheduling.
- No early stopping.
- No ensembling or uncertainty estimation.

### 15.3 Evaluation Limitations

- Single-threshold evaluation at 0.5 only.
- No confidence intervals or per-class breakdown.
- No lesion-level detection statistics.

### 15.4 Operational Risks

- Over-reliance on one dataset format.
- Potential silent data drift if source dataset structure changes.
- Limited runtime checks for malformed masks during preprocessing.

---

## 16. Recommended Improvements and Future Work

### 16.1 Immediate Engineering Upgrades

1. Replace `BCELoss` with `BCEWithLogitsLoss` and remove final sigmoid from model output, or use combined BCE+Dice.
2. Add learning rate scheduling (`ReduceLROnPlateau` or cosine schedule).
3. Add early stopping based on validation Dice.
4. Evaluate `unet_hybrid_best.pth` by default.
5. Add explicit nearest-neighbor interpolation for mask resizing.

### 16.2 Data and Generalization Upgrades

1. Add geometric/intensity augmentations (flip, rotate, elastic, gamma).
2. Include `normal` images in an auxiliary task or hard-negative setup.
3. Use stratified split by class if class labels are available per sample.

### 16.3 Evaluation Upgrades

1. Add IoU (Jaccard), precision, recall, specificity.
2. Report per-image metric distribution (median, IQR, not only mean).
3. Save overlay visualizations for audit trails.
4. Add bootstrapped confidence intervals.

### 16.4 Research Extensions

1. Compare with Attention U-Net, UNet++, DeepLabV3+.
2. Multi-task learning: segmentation + benign/malignant classification.
3. Test-time augmentation and model calibration.
4. External dataset validation for domain shift analysis.

---

## 17. Troubleshooting Guide

### 17.1 `Dataset directory not found`

Cause:
- BUSI dataset is missing or incorrectly placed.

Fix:
- Ensure dataset exists under `data/Dataset_BUSI_with_GT/`.

### 17.2 `No matched image/mask pairs found`

Cause:
- File naming mismatch (missing `_mask` naming convention).

Fix:
- Ensure each image `name.png` has `name_mask.png`.

### 17.3 `Model checkpoint not found`

Cause:
- Training not executed yet, or checkpoints deleted.

Fix:
- Run `python train_unet.py`.

### 17.4 Pylance import errors in VS Code

Cause:
- Wrong Python interpreter selected.

Fix:
- Select the project `venv/bin/python` interpreter and reload IDE.

### 17.5 Matplotlib cache permission warning

If you see a non-writable cache directory warning, run:

```bash
mkdir -p .matplotlib
export MPLCONFIGDIR=/Users/jimmy/breast_ultrasound_project/.matplotlib
```

### 17.6 Torch/OpenMP startup issues

Use the pinned versions in `requirements.txt`, especially:

- `torch==2.1.2`
- `torchvision==0.16.2`
- `numpy==1.26.4`

### 17.7 “It Runs, But It’s Slow”

On CPU, training and inference can be noticeably slow. Options:

- Use a CUDA-capable GPU if available (`torch.cuda.is_available()` should be `True`).
- Reduce input size (trade-off: boundary detail).
- Reduce epochs while iterating.
- Ensure you’re not accidentally running inside an environment that forces CPU-only PyTorch.

---

## 18. Code-Level Documentation by File

### 18.1 `exploration.py`

Purpose:

- Sanity-check raw dataset structure.
- Visualize sample image/mask pair.
- Estimate speckle characteristics via local variance/mean^2 ratio.
- Demonstrate denoising and compute PSNR/SSIM between original and denoised image.

Key outputs:

- Category counts in BUSI root.
- Several Matplotlib figures.
- Printed noise ratio and denoising quality metrics.

How to use it well:

- Run it once right after placing the dataset.
- Treat it as a “data handshake”: it helps you confirm the folder structure and inspect a few examples before you spend time training.

### 18.2 `preprocessing.py`

Purpose:

- Build processed train/val/test directories.
- Apply denoising + contrast enhancement.
- Normalize/resize and save transformed image-mask pairs.

Important implementation note:

- The script currently processes only `benign` and `malignant` folders.

How to use it well:

- Run it any time you change the preprocessing logic.
- If you adjust resizing or normalization, re-run preprocessing before training again (otherwise you’ll be training on stale processed data).

### 18.3 `unet_dataset.py`

Purpose:

- Create robust image-mask sample pairs from processed directories.
- Convert each pair into channel-first tensors.

Key design decision:

- Pairing by filename stem minimizes accidental misalignment.

How to use it well:

- If you get “No matched image/mask pairs found”, don’t fight the code—use it as a hint that filenames are off. In segmentation projects, silent mispairing is one of the easiest ways to waste days.

### 18.4 `unet_model.py`

Purpose:

- Define U-Net model architecture.

Notable detail:

- Mixed upsampling strategy (transpose convolution + interpolation).

How to use it well:

- Keep the model simple while you debug data.
- Once you trust the pipeline, swap in more advanced blocks (residuals, attention) and compare fairly.

### 18.5 `train_unet.py`

Purpose:

- Train segmentation model.
- Track train/val losses.
- Save final and best checkpoints.

Key behavior:

- Raises runtime error if loaders are empty.

How to use it well:

- Start with fewer epochs to confirm everything works.
- Only then crank epochs up for a “final run”.

### 18.6 `evaluate.py`

Purpose:

- Load trained model.
- Compute average test metrics.

Metric set:

- Dice, PSNR, SSIM, MSE, MAE.

How to use it well:

- Use it as a consistent scoreboard when you change one thing at a time (loss, preprocessing, augmentation).
- Don’t treat one number as the entire truth—inspect qualitative results too.

### 18.7 `inference.py`

Purpose:

- Batch inference over test images.
- Save predicted masks into `results/`.

Key behavior:

- Prefers best checkpoint if available.
- Restores prediction masks to original input dimensions.

How to use it well:

- Save overlays or side-by-side grids for presentations (easy extension).
- If you change input size (not 256×256), update inference resizing accordingly.

### 18.8 `test.py`

Purpose:

- Minimal quick Dice test loop using untrained/loaded model skeleton.

Note:

- For formal evaluation, `evaluate.py` should be treated as the authoritative script.

### 18.9 `requirements.txt`

Purpose:

- Pin dependencies for reproducibility.

Notable packages:

- PyTorch + torchvision
- OpenCV (headless)
- scikit-image, scikit-learn
- matplotlib, numpy, scipy

---

## 19. Ethical, Clinical, and Academic Notes

### 19.1 Clinical Use Disclaimer

This repository is an academic/research implementation. It is **not** validated for clinical deployment and must not be used as an autonomous diagnostic tool.

### 19.2 Data Privacy

If extending this work with local clinical data:

- De-identify all patient metadata.
- Follow institutional ethics approval processes.
- Comply with local and international data governance requirements.

### 19.3 Responsible Reporting

For coursework or publication:

- Report both strengths and failure cases.
- Avoid overstating clinical utility from single-dataset experiments.
- Include limitations and uncertainty in conclusions.

### 19.4 Academic Integrity

If this project is submitted for assessment:

- Clearly cite BUSI dataset source and any borrowed architectural ideas.
- Document which sections are original engineering contributions.
- Keep experiment logs for reproducible grading and review.

---

## 20. Conclusion

This project provides a complete baseline for breast ultrasound lesion segmentation using a U-Net pipeline with ultrasound-oriented preprocessing. The current implementation demonstrates all essential stages of a medical image segmentation system:

- data inspection,
- preprocessing,
- supervised training,
- quantitative evaluation,
- and prediction export.

Its modular structure makes it a strong foundation for both coursework documentation and deeper research extensions. The next major step is to strengthen experimental rigor with improved loss design, richer metrics, augmentation, deterministic controls, and comparative model studies.

With those additions, this codebase can evolve from a solid baseline implementation into a publication-quality experimental framework.

---

## 21. FAQ: The Questions People Actually Ask

### 21.1 “Why don’t you include the `normal` cases?”

Right now, the segmentation task in this repo assumes there is a lesion mask to learn from, so it uses only `benign` and `malignant`. `normal` images are still valuable (they teach the model what *not* to segment), but they require a design decision:

- either treat them as images with empty masks (all zeros),
- or move to a joint classification + segmentation setup,
- or build a two-stage pipeline (detect lesion presence, then segment).

All are valid; this repo simply chooses the simplest baseline first.

### 21.2 “Should I use Dice loss instead of BCE?”

Often, yes—especially when the foreground occupies a small area. BCE is stable and easy, but Dice directly optimizes overlap. A common practical choice is **BCE + Dice**. If you make that change, evaluate carefully and compare on the same split.

### 21.3 “My masks look blurry after preprocessing. Is that bad?”

It might be. Masks are *labels*, not images. When resizing masks, nearest-neighbor interpolation is usually preferred to preserve crisp edges. If your processed masks contain many gray levels, you’re likely introducing label noise.

### 21.4 “Can I train on a different image size?”

Yes. The model is fully convolutional, but you must change *everywhere* the repo assumes 256×256:

- preprocessing resize in `preprocessing.py`,
- dataset expectations in `unet_dataset.py` (comments) and any visualization logic,
- inference resize in `inference.py`.

Keep the pipeline consistent: train and inference must match.

### 21.5 “I got a good Dice score. Is that ‘publishable’?”

“Publishable” depends on context: baselines, dataset, split policy, validation strategy, and how honestly you report limitations. A single Dice number from one split is a starting point, not a conclusion. If you want to make claims, run multiple seeds and include confidence intervals (see Appendix C).

### 21.6 “What is the single best improvement I can make quickly?”

If you do only one improvement:

- switch to `BCEWithLogitsLoss` (numerically stable) and add Dice loss,
- and resize masks with nearest neighbor.

Those two changes alone can noticeably improve segmentation behavior in practice.

---

## 22. Glossary (Short, Practical Definitions)

- **BCE / Binary Cross Entropy**: A loss for binary targets; in segmentation it treats each pixel as an independent yes/no prediction.
- **Dice coefficient**: Overlap metric between predicted and true masks; common in medical segmentation.
- **IoU / Jaccard**: Another overlap metric; stricter than Dice for small overlaps.
- **CLAHE**: Contrast Limited Adaptive Histogram Equalization; boosts local contrast without over-amplifying noise too aggressively.
- **NLM (Non-Local Means)**: Denoising method that averages similar patches across the image to suppress noise while preserving structure.
- **Speckle**: Grainy texture typical of ultrasound; often modeled as multiplicative noise.
- **Sigmoid**: Activation that maps logits to probabilities in `[0, 1]`.
- **Thresholding**: Turning a probability map into a binary mask (e.g., `> 0.5`).
- **Data leakage**: Accidentally letting information from test/val leak into training (e.g., preprocessing using stats computed on the full dataset).

---

## 23. Appendix A: Adapting This Repo to Your Own Data

If you have your own ultrasound dataset (or any grayscale segmentation dataset), you can often reuse 80% of this code. The key is to be explicit about file naming and mask conventions.

### 23.1 Minimum Requirements

You need:

- an image directory,
- a mask directory,
- a 1-to-1 pairing rule (usually by filename stem),
- masks that are binary (0 for background, 255 or 1 for lesion).

### 23.2 Common Mask Conventions (Choose One and Stick to It)

Masks come in many forms:

- `0/255` uint8 PNGs (common and easy)
- `0/1` float arrays (common in ML pipelines)
- multi-class masks (values 0,1,2,...) for multiple structures

This repo assumes binary masks and normalizes to `[0,1]`.

### 23.3 Where to Modify

- If your folder structure differs: update `base_path` in `preprocessing.py`.
- If your mask naming differs: update pairing logic in `preprocessing.py` and `unet_dataset.py`.
- If your images are RGB: update `cv2.imread(..., cv2.IMREAD_GRAYSCALE)` and change `in_ch=3` in the model.

### 23.4 A Safe Workflow for Data Adaptation

1. First, make `exploration.py` work (visualize a few aligned image/mask pairs).
2. Then make `preprocessing.py` work (confirm processed masks still look correct).
3. Then run a tiny training (2 epochs) to confirm gradients flow and nothing crashes.
4. Only then run “real” training and start tweaking models.

---

## 24. Appendix B: “If I Had One More Week…” Experiments

These are realistic extensions that usually fit in a short project timeline and teach you something useful.

1. **BCE vs. Dice vs. BCE+Dice** (report Dice and IoU; show qualitative examples).
2. **Augmentation study** (flip/rotate vs. none; measure generalization).
3. **Threshold sweep** (0.3–0.7) and choose threshold by validation Dice.
4. **Calibration check** (probability maps: are 0.9 pixels actually correct 90% of the time?).
5. **Model comparison** (classic U-Net vs. a slightly deeper U-Net vs. Attention U-Net).
6. **Ablation** (remove CLAHE, remove denoising; compare).

The rule of thumb: change one thing at a time, keep your splits fixed, and write down what you did.

---

## 25. Appendix C: Suggested Reporting Checklist

If you’re writing a technical report or thesis chapter, this checklist helps you cover the things reviewers (and future-you) care about.

### 25.1 Data

- Dataset source and license/attribution (BUSI).
- Which subsets were used (`benign`, `malignant`, and whether `normal` was included).
- Split policy (percentages, random seed, and whether the split is patient-level if applicable).
- Preprocessing steps (denoising, CLAHE, resizing).

### 25.2 Model + Training

- Architecture summary (depth, channels, activations).
- Loss function(s) and why.
- Optimizer, learning rate, batch size, number of epochs.
- Hardware used (CPU/GPU) and runtime notes (approximate).

### 25.3 Evaluation

- Primary metric (Dice) and at least one secondary overlap metric (IoU).
- Qualitative examples: best/typical/failure.
- If possible: multiple seeds or confidence intervals.

### 25.4 Limitations

- Domain shift risk (different ultrasound machines/settings).
- Label noise / annotation variability.
- Small dataset and overfitting risk.

---

## 26. Appendix D: Citation, Attribution, and Project Conventions

### 26.1 How to Cite This Kind of Work (Practical Guidance)

If you’re writing a report, you typically cite:

- the dataset (BUSI),
- the general architecture family (U-Net),
- and any key methods you rely on (e.g., CLAHE / NLM) if they’re central to your contribution.

This README intentionally does not provide a “copy-paste citation” because citation style depends on your institution (APA/IEEE/ACM) and on the exact sources you used. The responsible approach is:

1. Locate the canonical dataset and paper references you used.
2. Cite the original sources rather than a random blog post.
3. In your methods section, clearly separate **what you implemented** from **what you adopted**.

### 26.2 What to Include in a Reproducible Submission Folder

If someone else will run your code (a grader, a lab mate, future-you), include:

- this repo (code),
- `requirements.txt` (dependencies),
- a short “run order” snippet (Section 13),
- and either:
  - the dataset itself (if licensing allows), or
  - a clear instruction for where to download it and where to place it in `data/`.

If you trained a model, include:

- the checkpoint(s) you are reporting (`models/unet_hybrid*.pth`),
- the exact split policy (or, better, a split manifest),
- and the command(s) you ran.

### 26.3 File/Folder Conventions Used Here (So You Don’t Have to Guess)

- Raw data lives in `data/` and is treated as read-only by convention.
- Generated/derived data lives in `data_processed/`.
- Model weights live in `models/`.
- Predictions and other outputs live in `results/`.

This separation keeps you from mixing “inputs” and “outputs” and makes it easier to delete and regenerate artifacts without fear.

### 26.4 A Tiny “Expected Console Output” Example (For Orientation)

Exact numbers will differ, but a healthy run often looks like this:

- Training prints per-epoch losses like:
  - `Epoch [1/50] Train Loss: ... Val Loss: ...`
  - `Saved improved checkpoint to: .../models/unet_hybrid_best.pth` (some epochs)
- Evaluation prints averages like:
  - `Average Dice: ...`
  - `Average SSIM: ...`
- Inference ends with:
  - `Inference complete. Saved <N> predictions to: .../results`

If you don’t see these “shape of output” messages, scroll up: an earlier exception usually explains what’s missing (dataset, processed folders, or model checkpoint).
