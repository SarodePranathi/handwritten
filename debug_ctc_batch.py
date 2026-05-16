import os
import io
import numpy as np
import pandas as pd
from PIL import Image

from htr.dataset import IamKaggleDataloader, build_vocab_from_texts
from htr.model import load_vocab

PARQUET = 'data/iam_kaggle/train/train.parquet'
MODEL_DIR = 'htr_model'
BATCH_SIZE = 8

# Load dataframe
print('Loading parquet:', PARQUET)
df = pd.read_parquet(PARQUET)
print('Rows in parquet:', len(df))

# Load or build vocab
vocab = None
try:
    vocab = load_vocab(MODEL_DIR)
    print('Loaded vocab from', MODEL_DIR)
except Exception:
    print('No vocab in', MODEL_DIR, '— building from texts')
    texts = [str(t) for t in df['text'].tolist()]
    vocab = build_vocab_from_texts(texts)
    print('Built vocab size:', len(vocab))

# Create dataloader
loader = IamKaggleDataloader(df, vocab, shuffle=False, augment=False)

gen = loader.batch_generator(batch_size=BATCH_SIZE, epochs=1)
try:
    images, flat_labels, input_lengths, label_lengths = next(gen)
except StopIteration:
    raise SystemExit('No batches yielded from dataloader')

print('\n--- Batch Debug ---')
print('images.shape:', images.shape, 'dtype:', images.dtype, 'min/max:', images.min(), images.max())
print('flat_labels.shape:', getattr(flat_labels, 'shape', None), 'dtype:', getattr(flat_labels, 'dtype', None))
print('input_lengths.shape:', input_lengths.shape, 'values[:5]:', input_lengths[:5])
print('label_lengths.shape:', label_lengths.shape, 'values[:5]:', label_lengths[:5])

# Reconstruct per-sample labels
labels_list = []
idx = 0
for L in label_lengths:
    labels_list.append(flat_labels[idx:idx+L].tolist())
    idx += L

print('\nFirst 2 label sequences (as ints):', labels_list[:2])

# Check CTC condition
ctc_ok = (input_lengths >= label_lengths)
print('\nCTC check per-sample (input_length >= label_length):', ctc_ok)
print('Any violations:', not ctc_ok.all())

# Print a few example images as stats
for i in range(min(3, images.shape[0])):
    print(f'image[{i}] mean/std/min/max:', images[i].mean(), images[i].std(), images[i].min(), images[i].max())

print('\nDone')
