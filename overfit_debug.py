import io
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
import time

from htr.dataset import _bytes_to_image_array, build_vocab_from_texts
from htr.model import build_htr_model, load_vocab

PARQUET = 'data/iam_kaggle/train/train.parquet'
MODEL_DIR = 'htr_model_overfit_debug'
N_SAMPLES = 5
STEPS = 300
PRINT_EVERY = 10
LR = 1e-5
BATCH_SIZE = 1
PRINT_EVERY = 10
LR = 1e-6

# Load data
print('Loading parquet...')
df = pd.read_parquet(PARQUET)
# select first N samples with valid image bytes and non-empty text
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

num_classes = len(vocab) + 1
blank_index = num_classes - 1

# Prepare images and labels
images = []
labels = []
for b, t in rows:
    img_arr = _bytes_to_image_array(b)
    images.append(img_arr)
    enc = [vocab.index(ch) for ch in t if ch in vocab]
    labels.append(enc)

images = np.stack(images, axis=0).astype(np.float32)
label_lengths = np.array([len(l) for l in labels], dtype=np.int32)
flat_labels = np.concatenate(labels).astype(np.int32)

# Build model with regularization disabled for the overfit sanity check.
model = build_htr_model(num_classes, dropout_rate=0.0, l2_reg=0.0)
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
            if idx == blank_index:
                prev = idx
                continue
            out.append(idx)
            prev = idx
        # map to chars
        out_chars = ''.join(vocab[i] for i in out if i < len(vocab))
        outs.append(out_chars)
    return outs

# Create ragged/sparse labels for CTC
row_lengths = label_lengths
ragged = tf.RaggedTensor.from_row_lengths(flat_labels, row_lengths).to_sparse()

print('Starting manual training on', images.shape[0], 'samples')
print('True texts:')
for i, (_, text) in enumerate(rows):
    print(f'  {i}: {text}')
print('input_length:', [int(images.shape[2] // 4)] * len(rows))
print('label_length:', label_lengths.tolist())
start = time.time()
for step in range(1, STEPS + 1):
    sample_index = (step - 1) % images.shape[0]
    batch_images = images[sample_index:sample_index + 1]
    batch_label_lengths = np.array([label_lengths[sample_index]], dtype=np.int32)
    batch_flat_labels = np.array(labels[sample_index], dtype=np.int32)
    batch_ragged = tf.RaggedTensor.from_row_lengths(batch_flat_labels, batch_label_lengths).to_sparse()

    with tf.GradientTape() as tape:
        logits = model(batch_images, training=True)  # (1, T, C)
        # compute label lengths and input lengths
        input_lengths = tf.fill([batch_images.shape[0]], tf.shape(logits)[1])
        y_true = batch_ragged
        # build dense only for lengths
        y_true_dense = tf.sparse.to_dense(y_true, default_value=-1)
        label_lengths_tf = tf.reduce_sum(tf.cast(tf.greater_equal(y_true_dense, 0), tf.int32), axis=1)
        loss = tf.nn.ctc_loss(labels=y_true,
                              logits=logits,
                              label_length=label_lengths_tf,
                              logit_length=input_lengths,
                              logits_time_major=False,
                              blank_index=blank_index)
        loss = tf.reduce_mean(loss)
    grads = tape.gradient(loss, model.trainable_weights)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))

    if step % PRINT_EVERY == 0 or step == 1:
        l = float(loss.numpy())
        preds = greedy_decode(logits.numpy())
        # raw argmax and map to characters
        raw_arg = np.argmax(logits.numpy(), axis=-1)[0]
        def idx_to_char(i):
            if i < len(vocab):
                return vocab[i]
            return '<BLANK>'
        raw_chars = ''.join(idx_to_char(i) for i in raw_arg[:120])
        # entropy check
        probs = tf.nn.softmax(logits, axis=-1).numpy()
        entropy = -np.sum(probs * np.log(probs + 1e-8), axis=-1)
        mean_entropy = float(np.mean(entropy))
        true_text = rows[sample_index][1]
        print(f"Step {step}/{STEPS} (sample {sample_index}) — loss: {l:.4f}")
        print('  True:', true_text)
        print('  Preds(decoded):', preds)
        print('  Raw(argmax slice):', raw_chars)
        print('  Mean entropy:', mean_entropy)

print('Done. Time elapsed:', time.time() - start)
# Save model weights for inspection
import os
os.makedirs(MODEL_DIR, exist_ok=True)
model.save_weights(MODEL_DIR + '/weights_debug.h5')
print('Weights saved to', MODEL_DIR + '/weights_debug.h5')
