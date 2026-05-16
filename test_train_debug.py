#!/usr/bin/env python
"""Debug training script."""
import os
import sys
import traceback

# Suppress TensorFlow warnings for clarity
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from htr.model import build_htr_model
from htr.dataset import IamKaggleDataloader, build_vocab_from_texts
import pandas as pd

def train():
    print("[*] Loading data...")
    sys.stdout.flush()
    
    df = pd.read_parquet(r"data/iam_kaggle/train/train.parquet")
    df = df.head(100)
    print(f"[*] Loaded {len(df)} rows")
    sys.stdout.flush()
    
    vocab = build_vocab_from_texts(df["text"].astype(str).tolist())
    num_classes = len(vocab) + 1
    print(f"[*] Vocab: {len(vocab)} chars, num_classes: {num_classes}")
    sys.stdout.flush()
    
    model = build_htr_model(num_classes)
    print("[*] Model built")
    sys.stdout.flush()
    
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
    sys.stdout.flush()
    
    loader = IamKaggleDataloader(df, vocab, shuffle=True)
    print("[*] DataLoader created")
    print("[*] Starting training...\n")
    sys.stdout.flush()
    
    epochs = 1
    batch_size = 16
    
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        sys.stdout.flush()
        
        epoch_loss = 0.0
        batch_count = 0
        
        try:
            for images, flat_labels, input_lengths, label_lengths in loader.batch_generator(
                batch_size=batch_size,
                epochs=1,
            ):
                batch_count += 1
                
                try:
                    sparse_labels = tf.RaggedTensor.from_row_lengths(
                        tf.cast(flat_labels, tf.int32),
                        tf.cast(label_lengths, tf.int32),
                    ).to_sparse()
                    
                    with tf.GradientTape() as tape:
                        y_pred = model(images, training=True)
                        loss = ctc_loss_fn(sparse_labels, y_pred)
                    
                    gradients = tape.gradient(loss, model.trainable_weights)
                    optimizer.apply_gradients(zip(gradients, model.trainable_weights))
                    
                    loss_val = float(loss.numpy()) if hasattr(loss, "numpy") else float(loss)
                    epoch_loss += loss_val
                    
                    if batch_count % 2 == 0:
                        print(f"  Batch {batch_count}: Loss = {loss_val:.4f}")
                        sys.stdout.flush()
                
                except Exception as batch_error:
                    print(f"  [ERROR in batch {batch_count}]: {batch_error}")
                    traceback.print_exc()
                    sys.stdout.flush()
                    raise
        
        except Exception as epoch_error:
            print(f"  [ERROR in epoch]: {epoch_error}")
            traceback.print_exc()
            sys.stdout.flush()
            raise
        
        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"  Epoch Loss: {float(avg_loss):.4f}\n")
        sys.stdout.flush()
    
    print("[*] Saving model...")
    saved_model_path = "htr_model/saved_model"
    model.save(saved_model_path)
    print(f"[OK] Model saved to {saved_model_path}")
    
    weights_path = "htr_model/weights.h5"
    model.save_weights(weights_path)
    print(f"[OK] Weights saved to {weights_path}")
    
    h5_path = "htr_model/model.h5"
    model.save(h5_path, save_format="h5")
    print(f"[OK] Full model saved to {h5_path}")
    
    print("\n[OK] Training completed successfully!")

if __name__ == "__main__":
    try:
        train()
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        traceback.print_exc()
        sys.exit(1)
