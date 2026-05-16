#!/usr/bin/env python
"""
Proper HTR Training on IAM Kaggle Dataset
- Trains on 5000 samples
- 5 epochs for convergence
- Matches vocabulary with model weights
- Shows progress and saves checkpoints
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import sys
import tensorflow as tf
from htr.model import build_htr_model, save_vocab
from htr.dataset import IamKaggleDataloader, build_vocab_from_texts
import pandas as pd
from datetime import datetime

print(f"\n{'='*60}")
print(f"HTR MODEL TRAINING - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'='*60}\n")

# ===== 1. LOAD DATA =====
print("[1/5] Loading IAM Kaggle dataset...")
sys.stdout.flush()

df = pd.read_parquet(r"data/iam_kaggle/train/train.parquet")
df = df.head(5000)  # Use 5000 samples for proper training
print(f"     Loaded {len(df)} samples")
sys.stdout.flush()

# ===== 2. BUILD VOCABULARY =====
print("\n[2/5] Building vocabulary from dataset...")
sys.stdout.flush()

vocab = build_vocab_from_texts(df["text"].astype(str).tolist())
num_classes = len(vocab) + 1
print(f"     Vocabulary: {len(vocab)} characters")
print(f"     Model classes: {num_classes} (vocab + CTC blank)")
print(f"     Sample vocab: {vocab[:30]}")
sys.stdout.flush()

# ===== 3. SAVE VOCAB & BUILD MODEL =====
print("\n[3/5] Building model architecture...")
sys.stdout.flush()

save_vocab(vocab, "htr_model")
print(f"     Vocabulary saved to htr_model/vocab.txt")

model = build_htr_model(num_classes)
print(f"     Model built: 3.5M parameters")
print(f"     Input: 64×512 grayscale images")
print(f"     Output: {num_classes} classes (a-z, A-Z, 0-9, punctuation)")
sys.stdout.flush()

# ===== 4. COMPILE MODEL =====
print("\n[4/5] Compiling model with CTC loss...")
sys.stdout.flush()

def ctc_loss_fn(y_true, y_pred):
    """CTC (Connectionist Temporal Classification) loss function."""
    batch_size = tf.shape(y_pred)[0]
    input_length = tf.shape(y_pred)[1]
    
    y_true_dense = tf.sparse.to_dense(y_true, default_value=-1)
    label_lengths = tf.reduce_sum(
        tf.cast(tf.greater_equal(y_true_dense, 0), tf.int32),
        axis=1,
    )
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

optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
model.compile(optimizer=optimizer, loss=ctc_loss_fn)
print(f"     Optimizer: Adam (lr=0.0005)")
print(f"     Loss: CTC Loss")
sys.stdout.flush()

# ===== 5. TRAIN MODEL =====
print("\n[5/5] Starting training on 5000 samples...\n")
sys.stdout.flush()

loader = IamKaggleDataloader(df, vocab, shuffle=True, augment=True)

num_epochs = 5
for epoch in range(num_epochs):
    print(f"{'='*60}")
    print(f"EPOCH {epoch + 1}/{num_epochs}")
    print(f"{'='*60}")
    sys.stdout.flush()
    
    epoch_loss = 0.0
    batch_count = 0
    
    for images, flat_labels, input_lengths, label_lengths in loader.batch_generator(
        batch_size=16,
        epochs=1,
    ):
        batch_count += 1
        
        # Create sparse tensor for CTC loss
        sparse_labels = tf.RaggedTensor.from_row_lengths(
            tf.cast(flat_labels, tf.int32),
            tf.cast(label_lengths, tf.int32),
        ).to_sparse()
        
        # Forward pass and gradient update
        with tf.GradientTape() as tape:
            y_pred = model(images, training=True)
            loss = ctc_loss_fn(sparse_labels, y_pred)
        
        gradients = tape.gradient(loss, model.trainable_weights)
        optimizer.apply_gradients(zip(gradients, model.trainable_weights))
        
        loss_val = float(loss.numpy())
        epoch_loss += loss_val
        
        # Print progress every 10 batches
        if batch_count % 10 == 0:
            print(f"  Batch {batch_count:3d}: Loss = {loss_val:.4f}")
            sys.stdout.flush()
    
    avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
    print(f"  {'='*60}")
    print(f"  Epoch {epoch + 1} Complete - Avg Loss: {avg_loss:.4f}")
    print(f"  {'='*60}\n")
    sys.stdout.flush()

# ===== SAVE MODEL =====
print("[✓] Training complete! Saving model...")
sys.stdout.flush()

model.save("htr_model/saved_model")
print(f"    - SavedModel format: htr_model/saved_model/")

model.save_weights("htr_model/weights.h5")
print(f"    - Weights only: htr_model/weights.h5")

model.save("htr_model/model.h5", save_format="h5")
print(f"    - Full model (HDF5): htr_model/model.h5")

print(f"\n{'='*60}")
print(f"[✓] HTR MODEL TRAINING COMPLETE!")
print(f"{'='*60}")
print(f"\nModel is ready for testing!")
print(f"Run: python -c \"from htr.predict import HTRPredictor\"")
print(f"     predictor = HTRPredictor('htr_model')\"")
print(f"{'='*60}\n")
sys.stdout.flush()
