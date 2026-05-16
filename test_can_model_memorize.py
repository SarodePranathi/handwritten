"""
CRITICAL TEST: Can the model memorize a single fixed output?
This isolates whether the issue is in the model, loss function, or data pipeline.

Test: Train model to predict the same character sequence for ANY input
If it CAN'T do this → model structure is broken
If it CAN → problem is alignment/CTC
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from htr.dataset import _bytes_to_image_array
from htr.model import build_htr_model, load_vocab

PARQUET = 'data/iam_kaggle/train/train.parquet'
N_SAMPLES = 3
STEPS = 100
PRINT_EVERY = 5
LR = 1e-3  # HIGH LR for this test (we just want to see if learning is possible)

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

# Prepare images
images = []
for b, t in rows:
    img_arr = _bytes_to_image_array(b)
    images.append(img_arr)
images = np.stack(images, axis=0).astype(np.float32)

# Load vocab
vocab = load_vocab('htr_model')
num_classes = len(vocab)

# **KEY TEST**: Create a fixed target sequence (always predict "hello")
target_text = "hello"
target_seq = [vocab.index(ch) for ch in target_text if ch in vocab]
T = images.shape[1] // 4  # input_length
print(f"\nTarget: '{target_text}'")
print(f"Target sequence: {target_seq}")
print(f"Input timesteps: {T}")

# Build model
model = build_htr_model(num_classes + 1, dropout_rate=0.0, l2_reg=0.0)
optimizer = tf.keras.optimizers.Adam(learning_rate=LR)

def loss_fn(logits, target_seq, target_len):
    """Mean CE loss for target sequence only (padded)"""
    batch_size = tf.shape(logits)[0]
    # Pad target to match T
    padded = np.full(T, num_classes, dtype=np.int32)  # blank padding
    for i, idx in enumerate(target_seq):
        if i < T:
            padded[i] = idx
    y_true = tf.constant([padded] * batch_size, dtype=tf.int32)
    loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y_true, logits=logits)
    mask = tf.cast(y_true != num_classes, tf.float32)
    return tf.reduce_mean(loss * mask)

print('\nStarting training (FIXED TARGET for all inputs)...')
for step in range(1, STEPS + 1):
    sample_idx = (step - 1) % len(images)
    batch_img = images[sample_idx:sample_idx+1]
    
    with tf.GradientTape() as tape:
        logits = model(batch_img, training=True)
        loss = loss_fn(logits, target_seq, len(target_seq))
    
    grads = tape.gradient(loss, model.trainable_weights)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))
    
    if step % PRINT_EVERY == 0 or step == 1:
        # Decode predictions
        preds_idx = np.argmax(logits.numpy()[0], axis=-1)
        pred_chars = []
        prev = -1
        for idx in preds_idx:
            if idx != prev and idx < num_classes:
                pred_chars.append(vocab[idx])
                prev = idx
            else:
                prev = idx
        pred_text = ''.join(pred_chars)
        
        l = float(loss.numpy())
        print(f"Step {step}/{STEPS} — loss: {l:.6f}")
        print(f"  Target: {target_text}")
        print(f"  Pred:   {pred_text}")
        print()

print('Test complete.')
print('INTERPRETATION:')
print('- If prediction converges to "hello" → model CAN learn → problem is CTC alignment')
print('- If prediction stays random → model architecture is broken')
