"""Evaluate HTR model on synthetic samples and report CER/WER.
Usage: python eval_synthetic.py --samples 200
"""
import argparse
import random
import numpy as np
from PIL import Image

from htr.dataset import SyntheticDataloader, get_default_vocab
from htr.predict import HTRPredictor


def edit_distance(a, b):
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
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1]


def normalize_text(t):
    return t.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()

    vocab = get_default_vocab()
    predictor = HTRPredictor("htr_model")
    dataloader = SyntheticDataloader(vocab, num_samples=args.samples)

    total_char_edits = 0
    total_chars = 0
    total_word_edits = 0
    total_words = 0

    for i in range(args.samples):
        # generate random text
        text_len = random.randint(3, 12)
        text = "".join(random.choices(vocab, k=text_len))
        img = dataloader._draw_handwritten_text(text)

        pred = predictor.predict(img)

        ref = normalize_text(text)
        hyp = normalize_text(pred)

        ref_chars = list(ref)
        hyp_chars = list(hyp)
        ref_words = ref.split()
        hyp_words = hyp.split()

        total_char_edits += edit_distance(ref_chars, hyp_chars)
        total_chars += max(1, len(ref_chars))
        total_word_edits += edit_distance(ref_words, hyp_words)
        total_words += max(1, len(ref_words))

        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{args.samples} samples...")

    cer = total_char_edits / total_chars if total_chars else 0.0
    wer = total_word_edits / total_words if total_words else 0.0

    print("\nSynthetic evaluation results")
    print(f"Samples: {args.samples}")
    print(f"CER: {cer:.4f}")
    print(f"WER: {wer:.4f}")


if __name__ == '__main__':
    main()
