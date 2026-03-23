"""
dashboard_api.py — FastAPI backend for the BUSI U-Net Dashboard
Drop this file into the root of your breast_ultrasound_project/ directory.
Run with: uvicorn dashboard_api:app --reload --port 8000
"""

import os
import json
import glob
import base64
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Paths (relative to project root) ────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
MODELS_DIR      = BASE_DIR / "models"
RESULTS_DIR     = BASE_DIR / "results"
DATA_PROC       = BASE_DIR / "data_processed"
TRAIN_LOG       = BASE_DIR / "train_log.json"   # written by patched train_unet.py

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

app = FastAPI(title="BUSI U-Net Dashboard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Helpers ──────────────────────────────────────────────────────────────────

def encode_image(path: Path) -> str:
    """Return base64-encoded PNG string for a given image path."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    _, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode("utf-8")


def overlay_mask_on_image(img_path: Path, mask_path: Path) -> str:
    """
    Returns base64 PNG of the original image (RGB) with the predicted
    mask overlaid as a semi-transparent green contour.
    """
    img  = cv2.imread(str(img_path),  cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        raise FileNotFoundError("Image or mask not found for overlay")

    # Resize mask to match image if needed
    if img.shape != mask.shape:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    binary = (mask > 127).astype(np.uint8) * 255

    # Draw filled green overlay (alpha=0.35)
    overlay = rgb.copy()
    overlay[binary == 255] = [0, 200, 80]
    blended = cv2.addWeighted(overlay, 0.35, rgb, 0.65, 0)

    # Draw contour on top
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, (0, 255, 100), 1)

    _, buf = cv2.imencode(".png", blended)
    return base64.b64encode(buf).decode("utf-8")


def list_images(directory: Path) -> list[str]:
    files = []
    for ext in IMG_EXTS:
        files += [p.name for p in directory.glob(f"*{ext}")]
        files += [p.name for p in directory.glob(f"*{ext.upper()}")]
    return sorted(set(files))


def dice_coefficient(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    pred_b = (pred > 127).astype(np.float32)
    gt_b   = (gt   > 127).astype(np.float32)
    inter  = (pred_b * gt_b).sum()
    return float(2 * inter / (pred_b.sum() + gt_b.sum() + eps))


def iou_score(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    pred_b = (pred > 127).astype(np.float32)
    gt_b   = (gt   > 127).astype(np.float32)
    inter  = (pred_b * gt_b).sum()
    union  = pred_b.sum() + gt_b.sum() - inter
    return float(inter / (union + eps))


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/dataset-summary")
def dataset_summary():
    """
    Returns split counts and model checkpoint availability.
    """
    splits = {}
    for split in ["train", "val", "test"]:
        img_dir  = DATA_PROC / split / "images"
        mask_dir = DATA_PROC / split / "masks"
        splits[split] = {
            "images": len(list_images(img_dir))  if img_dir.exists()  else 0,
            "masks":  len(list_images(mask_dir)) if mask_dir.exists() else 0,
        }

    checkpoints = {
        "unet_hybrid":      (MODELS_DIR / "unet_hybrid.pth").exists(),
        "unet_hybrid_best": (MODELS_DIR / "unet_hybrid_best.pth").exists(),
    }
    predictions = len(list_images(RESULTS_DIR)) if RESULTS_DIR.exists() else 0

    return {
        "splits":      splits,
        "checkpoints": checkpoints,
        "predictions": predictions,
    }


@app.get("/training-history")
def training_history():
    """
    Returns per-epoch train/val loss from train_log.json.
    If the log doesn't exist yet, returns an empty list and instructions.
    """
    if not TRAIN_LOG.exists():
        return {
            "epochs": [],
            "note": (
                "train_log.json not found. "
                "Add the logging snippet from the dashboard README to train_unet.py."
            ),
        }
    with open(TRAIN_LOG) as f:
        data = json.load(f)
    return {"epochs": data}


@app.get("/metrics")
def metrics():
    """
    Computes per-image Dice and IoU over the test split by comparing
    results/ predictions against data_processed/test/masks/.
    Returns per-image breakdown plus aggregate stats.
    """
    pred_dir = RESULTS_DIR
    gt_dir   = DATA_PROC / "test" / "masks"

    if not pred_dir.exists() or not gt_dir.exists():
        raise HTTPException(
            status_code=404,
            detail="results/ or data_processed/test/masks/ not found. "
                   "Run inference.py first."
        )

    pred_files = list_images(pred_dir)
    if not pred_files:
        raise HTTPException(status_code=404, detail="No prediction files found in results/")

    records = []
    for fname in pred_files:
        pred_path = pred_dir / fname
        stem = Path(fname).stem
        # Find matching ground-truth mask (handles _mask suffix variants)
        gt_candidates = [
            gt_dir / fname,
            gt_dir / f"{stem}_mask.png",
            gt_dir / f"{stem.replace('_mask', '')}_mask.png",
        ]
        gt_path = next((p for p in gt_candidates if p.exists()), None)
        if gt_path is None:
            continue

        pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
        gt   = cv2.imread(str(gt_path),   cv2.IMREAD_GRAYSCALE)
        if pred is None or gt is None:
            continue
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

        dice = dice_coefficient(pred, gt)
        iou  = iou_score(pred, gt)
        records.append({"filename": fname, "dice": round(dice, 4), "iou": round(iou, 4)})

    if not records:
        raise HTTPException(status_code=404, detail="No matched prediction/mask pairs found.")

    dice_vals = [r["dice"] for r in records]
    iou_vals  = [r["iou"]  for r in records]

    return {
        "per_image": records,
        "aggregate": {
            "dice_mean":   round(float(np.mean(dice_vals)),   4),
            "dice_median": round(float(np.median(dice_vals)), 4),
            "dice_std":    round(float(np.std(dice_vals)),    4),
            "iou_mean":    round(float(np.mean(iou_vals)),    4),
            "iou_median":  round(float(np.median(iou_vals)),  4),
            "iou_std":     round(float(np.std(iou_vals)),     4),
            "n":           len(records),
        },
    }


@app.get("/test-images")
def test_images(limit: int = 20, offset: int = 0):
    """
    Returns a paginated list of test image filenames.
    """
    img_dir = DATA_PROC / "test" / "images"
    if not img_dir.exists():
        raise HTTPException(status_code=404, detail="data_processed/test/images not found")
    files = list_images(img_dir)
    return {
        "total":    len(files),
        "offset":   offset,
        "limit":    limit,
        "filenames": files[offset: offset + limit],
    }


@app.get("/image/{filename}")
def get_image(filename: str, split: str = "test"):
    """
    Returns base64-encoded original image from a given split.
    """
    img_path = DATA_PROC / split / "images" / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Image not found: {img_path}")
    return {"filename": filename, "split": split, "data": encode_image(img_path)}


@app.get("/mask/{filename}")
def get_mask(filename: str, kind: str = "gt", split: str = "test"):
    """
    Returns base64-encoded mask.
    kind='gt'   → ground truth from data_processed/{split}/masks/
    kind='pred' → prediction from results/
    """
    if kind == "pred":
        mask_path = RESULTS_DIR / filename
    else:
        stem = Path(filename).stem
        # Try both naming conventions
        gt_dir = DATA_PROC / split / "masks"
        mask_path = gt_dir / filename
        if not mask_path.exists():
            mask_path = gt_dir / f"{stem}_mask.png"

    if not mask_path.exists():
        raise HTTPException(status_code=404, detail=f"Mask not found: {mask_path}")
    return {"filename": filename, "kind": kind, "data": encode_image(mask_path)}


@app.get("/overlay/{filename}")
def get_overlay(filename: str, split: str = "test"):
    """
    Returns base64-encoded overlay: original image + predicted mask contour.
    """
    img_path  = DATA_PROC / split / "images" / filename
    pred_path = RESULTS_DIR / filename

    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Image not found: {img_path}")
    if not pred_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Prediction not found for {filename}. Run inference.py first."
        )
    return {
        "filename": filename,
        "data": overlay_mask_on_image(img_path, pred_path),
    }


@app.get("/dice-distribution")
def dice_distribution(bins: int = 10):
    """
    Returns histogram data for per-image Dice scores.
    """
    result = metrics()
    dice_vals = [r["dice"] for r in result["per_image"]]
    counts, edges = np.histogram(dice_vals, bins=bins, range=(0.0, 1.0))
    return {
        "bins":   [round(float(e), 3) for e in edges],
        "counts": [int(c) for c in counts],
    }