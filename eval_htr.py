"""Evaluate HTR model accuracy on IAM Kaggle dataset (CER/WER)."""

import argparse
import io
import os
from typing import List

import pandas as pd
from PIL import Image

from htr.predict import HTRPredictor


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
    text = text.strip()
    if lowercase:
        text = text.lower()
    return text


def bytes_to_image(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes))


def evaluate(dataset_path: str, model_dir: str, limit: int, lowercase: bool) -> None:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_parquet(dataset_path)
    if limit > 0:
        df = df.head(limit)

    predictor = HTRPredictor(model_dir)

    total_char_edits = 0
    total_chars = 0
    total_word_edits = 0
    total_words = 0
    processed = 0

    for _, row in df.iterrows():
        ref = normalize_text(str(row["text"]), lowercase)
        image_obj = row["image"]
        if not isinstance(image_obj, dict) or "bytes" not in image_obj:
            continue

        image = bytes_to_image(image_obj["bytes"])
        pred = normalize_text(predictor.predict(image), lowercase)

        ref_chars = list(ref)
        pred_chars = list(pred)
        ref_words = ref.split()
        pred_words = pred.split()

        total_char_edits += edit_distance(ref_chars, pred_chars)
        total_chars += max(1, len(ref_chars))
        total_word_edits += edit_distance(ref_words, pred_words)
        total_words += max(1, len(ref_words))
        processed += 1

        if processed % 50 == 0:
            print(f"Processed {processed} samples...")

    cer = total_char_edits / total_chars if total_chars else 0.0
    wer = total_word_edits / total_words if total_words else 0.0

    print("\nEvaluation results")
    print(f"Samples: {processed}")
    print(f"CER: {cer:.4f}")
    print(f"WER: {wer:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HTR model on IAM Kaggle dataset")
    parser.add_argument(
        "--dataset",
        default=r"data/iam_kaggle/test/test.parquet",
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
