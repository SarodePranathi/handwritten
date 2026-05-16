#!/usr/bin/env python
"""Simple HTR training on 100 samples - get working model fast."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from htr.model import build_htr_model, save_vocab
from htr.dataset import IamKaggleDataloader, build_vocab_from_texts
import pandas as pd

print("[*] Loading 100 samples from IAM...")
df = pd.read_parquet(r"data/iam_kaggle/train/train.parquet")
df = df.head(100)
print(f"[*] Loaded {len(df)} rows")

# Build vocab from this subset
vocab = build_vocab_from_texts(df["text"].astype(str).tolist())
num_classes = len(vocab) + 1
print(f"[*] Vocab: {len(vocab)} chars, Model classes: {num_classes}")

# Save vocab FIRST so it matches weights
save_vocab(vocab, "htr_model")
print(f"[*] Vocab saved")

# Build model
model = build_htr_model(num_classes)
print("[*] Model built")

# CTC loss function
def ctc_loss_fn(y_true, y_pred):
    batch_size = tf.shape(y_pred)[0]
    input_length = tf.shape(y_pred)[1]
    y_true_dense = tf.sparse.to_dense(y_true, default_value=-1)
    label_lengths = tf.reduce_sum(tf.cast(tf.greater_equal(y_true_dense, 0), tf.int32), axis=1)
    input_lengths = tf.fill([batch_size], input_length)
    loss = tf.nn.ctc_loss(
        labels=tf.cast(y_true_dense, tf.int32),
        logits=y_pred,
        label_length=label_lengths,
        logit_length=input_lengths,
        logits_time_major=False,
        blank_index=num_classes - 1,
    )
    return tf.reduce_mean(loss)

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss=ctc_loss_fn)
print("[*] Model compiled")

# Create dataloader
loader = IamKaggleDataloader(df, vocab, shuffle=True)
print("[*] Dataloader created")

# Train
print("[*] Training...")
for epoch in range(1):
    print(f"\nEpoch 1/1")
    epoch_loss = 0.0
    batch_count = 0
    
    for images, flat_labels, input_lengths, label_lengths in loader.batch_generator(batch_size=16, epochs=1):
        batch_count += 1
        
        sparse_labels = tf.RaggedTensor.from_row_lengths(
            tf.cast(flat_labels, tf.int32),
            tf.cast(label_lengths, tf.int32),
        ).to_sparse()
        
        with tf.GradientTape() as tape:
            y_pred = model(images, training=True)
            loss = ctc_loss_fn(sparse_labels, y_pred)
        
        gradients = tape.gradient(loss, model.trainable_weights)
        optimizer.apply_gradients(zip(gradients, model.trainable_weights))
        
        loss_val = float(loss.numpy())
        epoch_loss += loss_val
        
        if batch_count % 2 == 0:
            print(f"  Batch {batch_count}: Loss = {loss_val:.4f}")
    
    avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
    print(f"  Epoch Loss: {avg_loss:.4f}")

print("\n[*] Saving model...")
model.save("htr_model/saved_model")
model.save_weights("htr_model/weights.h5")
model.save("htr_model/model.h5", save_format="h5")
print("[OK] Model training complete!")
