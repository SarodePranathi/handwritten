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

text = str(row.get('text','')).strip()
if isinstance(row.get('image'), dict):
    b = row.get('image')['bytes']
else:
    b = row.get('image.bytes') if 'image.bytes' in row else row.get('image')
img = _bytes_to_image_array(b)

vocab = load_vocab('htr_model')
num_classes = len(vocab) + 1
blank_index = num_classes - 1

model = build_htr_model(num_classes, dropout_rate=0.0, l2_reg=0.0)
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)

# Store initial weights
initial_weights = [w.numpy().copy() for w in model.trainable_weights]

# One forward-backward pass
with tf.GradientTape() as tape:
    logits = model(img[np.newaxis, ...], training=True)
    # Dummy loss (MSE to check gradients flow)
    loss = tf.reduce_mean((logits - tf.random.normal(tf.shape(logits))) ** 2)

grads = tape.gradient(loss, model.trainable_weights)

print('=== GRADIENT FLOW CHECK ===')
print('Number of trainable variables:', len(model.trainable_weights))
for i, (var, grad) in enumerate(zip(model.trainable_weights, grads)):
    if grad is None:
        print(f'Variable {i}: {var.name} → GRADIENT IS NONE (NO FLOW)')
    else:
        grad_norm = float(tf.reduce_mean(tf.abs(grad)).numpy())
        var_norm = float(tf.reduce_mean(tf.abs(var)).numpy())
        print(f'Variable {i}: {var.name} → grad_norm={grad_norm:.6f}, var_norm={var_norm:.6f}')

# Apply one step
optimizer.apply_gradients(zip(grads, model.trainable_weights))

print('\n=== WEIGHT CHANGE CHECK (after 1 step) ===')
for i, (var, initial) in enumerate(zip(model.trainable_weights, initial_weights)):
    change = np.abs(var.numpy() - initial).mean()
    print(f'Variable {i}: mean_change={change:.8f}')

# Blank probability check
print('\n=== BLANK PROBABILITY ===')
logits = model(img[np.newaxis, ...], training=False).numpy()
probs = tf.nn.softmax(logits, axis=-1).numpy()
blank_probs = probs[0, :, blank_index]
print(f'Mean blank probability: {np.mean(blank_probs):.6f}')
print(f'Blank probs (first 20 timesteps): {blank_probs[:20].tolist()}')
print(f'Other class probs (first 20 timesteps, argmax): {np.max(probs[0, :20, :], axis=-1).tolist()}')

print('\n=== IMAGE STATS ===')
print(f'Image min/max: {img.min():.4f} / {img.max():.4f}')
print(f'Image shape: {img.shape}')
print(f'Logits min/max: {logits.min():.4f} / {logits.max():.4f}')
print(f'Probs min/max: {probs.min():.6f} / {probs.max():.6f}')
