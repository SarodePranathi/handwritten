"""Evaluate HTR and Tesseract OCR model accuracy on IAM Kaggle dataset (CER/WER)."""

import argparse
import io
import os
import sys
from typing import List, Tuple

import pandas as pd
from PIL import Image, ImageOps, ImageFilter
import pytesseract
import numpy as np

# Ensure we can import from htr module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from htr.predict import HTRPredictor

# Tesseract configuration (match app.py settings)
OCR_LANG = os.getenv("OCR_LANG", "eng")
TESSDATA_DIR = os.getenv("TESSDATA_DIR")
# Set Tesseract command path explicitly for Windows if not in PATH
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def edit_distance(a: List[str], b: List[str]) -> int:
    """Compute Levenshtein distance between two token lists."""
    if not a:
        return len(b)
    if not b:
        return len(a)

    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        dp[i][0] = i
    for j in range(len(b) + 1):
        dp[0][j] = j

    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[-1][-1]


def normalize_text(text: str, lowercase: bool) -> str:
    text = str(text).strip()
    if lowercase:
        text = text.lower()
    return text


def bytes_to_image(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes))


def get_image_bytes(row) -> bytes:
    """Support both nested parquet rows and flattened fastparquet columns."""
    image_obj = row.get("image")
    if isinstance(image_obj, dict) and image_obj.get("bytes"):
        return image_obj["bytes"]

    flat_bytes = row.get("image.bytes")
    if isinstance(flat_bytes, (bytes, bytearray)):
        return bytes(flat_bytes)

    return b""


def run_tesseract(image: Image.Image) -> str:
    """Run Tesseract OCR on image using similar preprocessing as app.py"""
    try:
        # Basic preprocessing to help OCR with handwriting.
        processed = ImageOps.grayscale(image)
        processed = ImageOps.autocontrast(processed)
        processed = processed.filter(ImageFilter.MedianFilter(size=3))
        processed = processed.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

        # Upscale for better character clarity.
        width, height = processed.size
        processed = processed.resize((width * 2, height * 2))

        # Use LSTM-only OCR engine and allow language override via env.
        ocr_base = f"--oem 1 -l {OCR_LANG} --psm 3"
        if TESSDATA_DIR:
            ocr_base += f" --tessdata-dir {TESSDATA_DIR}"

        return pytesseract.image_to_string(processed, config=ocr_base)
    except Exception:
        return ""


def evaluate(dataset_path: str, model_dir: str, limit: int, lowercase: bool) -> None:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_parquet(dataset_path)
    if limit > 0:
        df = df.head(limit)

    print(f"Loading HTR model from {model_dir}...")
    try:
        htr_predictor = HTRPredictor(model_dir)
    except Exception as e:
        print(f"Failed to load HTR model: {e}")
        htr_predictor = None

    results = {
        "HTR": {"char_edits": 0, "chars": 0, "word_edits": 0, "words": 0},
        "OCR": {"char_edits": 0, "chars": 0, "word_edits": 0, "words": 0},
    }
    
    processed = 0
    total = len(df)

    print(f"Evaluating {total} samples...")

    for _, row in df.iterrows():
        ref = normalize_text(str(row["text"]), lowercase)
        if not ref:
            continue

        image_bytes = get_image_bytes(row)
        if not image_bytes:
            continue

        try:
            image = bytes_to_image(image_bytes)
        except Exception:
            continue

        # Ground Truth
        ref_chars = list(ref)
        ref_words = ref.split()
        
        # 1. Evaluate HTR
        if htr_predictor:
            try:
                htr_pred = normalize_text(htr_predictor.predict(image), lowercase)
                htr_chars = list(htr_pred)
                htr_words = htr_pred.split()
                
                results["HTR"]["char_edits"] += edit_distance(ref_chars, htr_chars)
                results["HTR"]["chars"] += max(1, len(ref_chars))
                results["HTR"]["word_edits"] += edit_distance(ref_words, htr_words)
                results["HTR"]["words"] += max(1, len(ref_words))
            except Exception:
                pass

        # 2. Evaluate OCR (Tesseract)
        try:
            ocr_pred = normalize_text(run_tesseract(image), lowercase)
            ocr_chars = list(ocr_pred)
            ocr_words = ocr_pred.split()
            
            results["OCR"]["char_edits"] += edit_distance(ref_chars, ocr_chars)
            results["OCR"]["chars"] += max(1, len(ref_chars))
            results["OCR"]["word_edits"] += edit_distance(ref_words, ocr_words)
            results["OCR"]["words"] += max(1, len(ref_words))
        except Exception:
            pass

        processed += 1
        if processed % 50 == 0:
            print(f"Processed {processed}/{total} samples...")

    print("\n" + "="*40)
    print("EVALUATION RESULTS (Lower is better)")
    print("="*40)
    print(f"Samples Evaluated: {processed}")
    
    if htr_predictor:
        htr_cer = results["HTR"]["char_edits"] / results["HTR"]["chars"] if results["HTR"]["chars"] else 0.0
        htr_wer = results["HTR"]["word_edits"] / results["HTR"]["words"] if results["HTR"]["words"] else 0.0
        print(f"\nHTR Model (CNN+LSTM+CTC):")
        print(f"  CER: {htr_cer:.4f} ({htr_cer*100:.2f}%)")
        print(f"  WER: {htr_wer:.4f} ({htr_wer*100:.2f}%)")
    
    ocr_cer = results["OCR"]["char_edits"] / results["OCR"]["chars"] if results["OCR"]["chars"] else 0.0
    ocr_wer = results["OCR"]["word_edits"] / results["OCR"]["words"] if results["OCR"]["words"] else 0.0
    print(f"\nTesseract OCR:")
    print(f"  CER: {ocr_cer:.4f} ({ocr_cer*100:.2f}%)")
    print(f"  WER: {ocr_wer:.4f} ({ocr_wer*100:.2f}%)")
    print("="*40)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HTR and OCR models on IAM Kaggle dataset")
    parser.add_argument(
        "--dataset",
        default=r"data\iam_kaggle\test\test.parquet",
        help="Path to test.parquet",
    )
    parser.add_argument(
        "--model-dir",
        default=r"htr_model",
        help="Path to trained model directory",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Limit number of samples (0 = all)",
    )
    parser.add_argument(
        "--lowercase",
        action="store_true",
        help="Lowercase text before computing CER/WER",
    )

    args = parser.parse_args()
    evaluate(args.dataset, args.model_dir, args.limit, args.lowercase)


if __name__ == "__main__":
    main()
