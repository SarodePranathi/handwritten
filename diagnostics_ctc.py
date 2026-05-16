import numpy as np
import pandas as pd
import tensorflow as tf
from htr.dataset import _bytes_to_image_array, build_vocab_from_texts
from htr.model import build_htr_model, load_vocab

PARQUET = 'data/iam_kaggle/train/train.parquet'

print('Loading parquet...')
df = pd.read_parquet(PARQUET)
row = None
for _, r in df.iterrows():
    text = str(r.get('text', '')).strip()
    image_field = r.get('image')
    if isinstance(image_field, dict):
        img_bytes = image_field.get('bytes')
    else:
        img_bytes = r.get('image.bytes') if 'image.bytes' in r else r.get('image')
    if not text or not img_bytes:
        continue
    row = r
    break

if row is None:
    raise SystemExit('No valid sample found in parquet')

text = str(row.get('text','')).strip()
print('\n=== Sample text ===')
print(text)

# Load or build vocab
try:
    vocab = load_vocab('htr_model')
    print('\nLoaded vocab from htr_model')
except Exception:
    vocab = build_vocab_from_texts([text])
    print('\nBuilt vocab from sample text')

print('Vocab size:', len(vocab))
blank_index = len(vocab)
print('Blank index:', blank_index)

# Encoding
enc = [vocab.index(ch) for ch in text if ch in vocab]
print('\nEncoded labels (first 200):', enc[:200])

# Image -> array
if isinstance(row.get('image'), dict):
    b = row.get('image')['bytes']
else:
    b = row.get('image.bytes') if 'image.bytes' in row else row.get('image')
img = _bytes_to_image_array(b)
print('\nImage shape:', img.shape, 'dtype:', img.dtype, 'min/max:', img.min(), img.max())

# Build model and run forward pass
num_classes = len(vocab) + 1
model = build_htr_model(num_classes, dropout_rate=0.0, l2_reg=0.0)
logits = model(img[np.newaxis, ...], training=False).numpy()
print('\nLogits shape:', logits.shape)

arg = np.argmax(logits, axis=-1)[0]
print('\nArgmax (first 120 timesteps):')
print(arg[:120].tolist())

(unique, counts) = np.unique(arg, return_counts=True)
print('\nArgmax unique counts:')
for u, c in zip(unique.tolist(), counts.tolist()):
    label = f'BLANK({blank_index})' if u == blank_index else str(u)
    print(f'  {label}: {c}')

# Input vs label length
input_len = int(logits.shape[1])
label_len = len(enc)
print('\ninput_length:', input_len, 'label_length:', label_len)
print('input_length >= label_length ?', input_len >= label_len)

# Show a small slice of logits probabilities for blank vs some chars
try:
    import scipy.special
    probs = scipy.special.softmax(logits, axis=-1)
    # show mean prob of blank across time
    blank_probs = probs[0, :, blank_index]
    print('\nMean blank probability over time (first 20 timesteps):', blank_probs[:20].tolist())
except Exception:
    pass

print('\nDiagnostics complete.')
