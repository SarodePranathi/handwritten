"""
Simplified training WITHOUT CTC — use direct classification loss instead.
This isolates whether the problem is CTC-specific or model-wide.

Approach: Predict character at each timestep independently (sequence-to-sequence).
"""
import io
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
import time

from htr.dataset import _bytes_to_image_array, build_vocab_from_texts
from htr.model import build_htr_model, load_vocab

PARQUET = 'data/iam_kaggle/train/train.parquet'
MODEL_DIR = 'htr_model_simple_loss_debug'
N_SAMPLES = 5
STEPS = 300
PRINT_EVERY = 10
LR = 1e-4  # Increased from 1e-6 to give more signal
BATCH_SIZE = 1

# Load data
print('Loading parquet...')
df = pd.read_parquet(PARQUET)
rows = []
for _, r in df.iterrows():
    text = str(r.get('text', '')).strip()
    image_field = r.get('image')
    if isinstance(image_field, dict):
        img_bytes = image_field.get('bytes')
    else:
        img_bytes = r.get('image.bytes')
    if not text or not img_bytes:
        continue
    rows.append((img_bytes, text))
    if len(rows) >= N_SAMPLES:
        break

if len(rows) < N_SAMPLES:
    raise SystemExit('Not enough valid samples')

# Load or build vocab
try:
    vocab = load_vocab('htr_model')
    print('Loaded vocab from htr_model')
except Exception:
    texts = [t for _, t in rows]
    vocab = build_vocab_from_texts(texts)
    print('Built vocab from samples, size', len(vocab))

num_classes = len(vocab)

# Prepare images and labels
images = []
labels = []
for b, t in rows:
    img_arr = _bytes_to_image_array(b)
    images.append(img_arr)
    enc = [vocab.index(ch) for ch in t if ch in vocab]
    labels.append(enc)

images = np.stack(images, axis=0).astype(np.float32)

# Build model
model = build_htr_model(num_classes + 1, dropout_rate=0.0, l2_reg=0.0)
optimizer = tf.keras.optimizers.Adam(learning_rate=LR)

# Helper: decode logits to string
def greedy_decode(logits):
    # logits shape: (batch, time, classes)
    seqs = np.argmax(logits, axis=-1)
    outs = []
    for s in seqs:
        prev = -1
        out = []
        for idx in s:
            if idx == prev:
                prev = idx
                continue
            if idx == num_classes:  # blank-like (but we're NOT using CTC)
                prev = idx
                continue
            out.append(idx)
            prev = idx
        # map to chars
        out_chars = ''.join(vocab[i] for i in out if i < len(vocab))
        outs.append(out_chars)
    return outs

print('Starting SIMPLE LOSS training on', images.shape[0], 'samples')
print('True texts:')
for i, (_, text) in enumerate(rows):
    print(f'  {i}: {text}')
print()

start = time.time()
for step in range(1, STEPS + 1):
    sample_index = (step - 1) % images.shape[0]
    batch_images = images[sample_index:sample_index + 1]  # (1, 64, 512, 1)

    with tf.GradientTape() as tape:
        logits = model(batch_images, training=True)  # (1, T, num_classes+1)
        # Simplification: pad labels to match timesteps or use only first N timesteps
        # For now, use first min(T, label_len) timesteps and predict the sequence
        label_seq = labels[sample_index]
        T = logits.shape[1]
        
        # Pad labels with -1 (ignore index) to match T
        padded_labels = np.full(T, num_classes, dtype=np.int32)  # blank for padding
        for i, label_idx in enumerate(label_seq):
            if i < T:
                padded_labels[i] = label_idx
        
        # Compute sparse softmax cross-entropy on each timestep
        # y_pred: (1, T, num_classes+1)
        # y_true: (1, T) with indices in [0, num_classes]
        y_true = tf.constant([padded_labels], dtype=tf.int32)
        loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y_true, logits=logits)
        # Mask out padded positions
        mask = tf.cast(y_true != num_classes, tf.float32)
        loss = tf.reduce_mean(loss * mask)

    grads = tape.gradient(loss, model.trainable_weights)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))

    if step % PRINT_EVERY == 0 or step == 1:
        l = float(loss.numpy())
        preds = greedy_decode(logits.numpy())
        true_text = rows[sample_index][1]
        print(f"Step {step}/{STEPS} (sample {sample_index}) — loss: {l:.4f}")
        print('  True:', true_text)
        print('  Pred:', preds[0])
        print()

print('Done. Time elapsed:', time.time() - start)
import os
os.makedirs(MODEL_DIR, exist_ok=True)
model.save_weights(MODEL_DIR + '/weights_simple_loss.h5')
print('Weights saved to', MODEL_DIR + '/weights_simple_loss.h5')
