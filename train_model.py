"""
Training script for CNN+LSTM+CTC handwritten text recognition model.
Generates synthetic data and trains the model from scratch.
"""

import os
import sys
import numpy as np
import tensorflow as tf
import pandas as pd

# Ensure we can import from htr module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from htr.model import build_htr_model, save_vocab, load_vocab, IMG_HEIGHT, IMG_WIDTH
from htr.dataset import (
    SyntheticDataloader,
    IamKaggleDataloader,
    get_default_vocab,
    build_vocab_from_texts,
)


def train_htr_model(
    model_dir: str,
    num_samples: int = 500,
    batch_size: int = 8,
    epochs: int = 5,
    learning_rate: float = 0.001,
) -> None:
    """
    Train the HTR model on synthetic data.
    
    Args:
        model_dir: Directory to save model and vocab
        num_samples: Number of synthetic samples to generate
        batch_size: Training batch size
        epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
    """
    
    print("[*] Initializing training...")
    
    # Create model directory
    os.makedirs(model_dir, exist_ok=True)
    
    # Setup vocabulary and save it
    vocab = get_default_vocab()
    save_vocab(vocab, model_dir)
    print(f"[*] Vocabulary saved: {len(vocab)} characters")
    
    # Build model
    num_classes = len(vocab) + 1  # +1 for CTC blank
    model = build_htr_model(num_classes)
    print("[*] Model architecture created")
    print(model.summary())
    
    # Compile with CTC loss
    def ctc_loss_fn(y_true, y_pred):
        """CTC loss - y_true is sparse tensor. Compute label lengths from dense
        view but pass the original sparse labels into tf.nn.ctc_loss."""
        batch_size = tf.shape(y_pred)[0]
        input_length = tf.shape(y_pred)[1]

        # y_true is a SparseTensor; build dense view only to compute lengths
        y_true_dense = tf.sparse.to_dense(y_true, default_value=-1)

        # Calculate label lengths (number of non-negative values per row)
        label_lengths = tf.reduce_sum(
            tf.cast(tf.greater_equal(y_true_dense, 0), tf.int32),
            axis=1,
        )

        input_lengths = tf.fill([batch_size], input_length)

        # Pass the original sparse labels to tf.nn.ctc_loss
        loss = tf.nn.ctc_loss(
            labels=y_true,
            logits=y_pred,
            label_length=label_lengths,
            logit_length=input_lengths,
            logits_time_major=False,
            blank_index=num_classes - 1,
        )

        # Return mean loss
        return tf.reduce_mean(loss)
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=ctc_loss_fn)
    print("[*] Model compiled with CTC loss")
    
    # Create synthetic dataset
    print(f"\n[*] Generating synthetic dataset ({num_samples} samples)...")
    dataloader = SyntheticDataloader(vocab, num_samples=num_samples)
    
    # Training loop
    print(f"[*] Starting training ({epochs} epochs, batch_size={batch_size})...\n")
    
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        
        epoch_loss = 0
        batch_count = 0
        
        for images, flat_labels, input_lengths, label_lengths in dataloader.batch_generator(batch_size, epochs=1):
            # Reshape labels for CTC - convert to sparse tensor
            sparse_labels = tf.RaggedTensor.from_row_lengths(
                tf.cast(flat_labels, tf.int32), 
                tf.cast(label_lengths, tf.int32)
            ).to_sparse()
            
            with tf.GradientTape() as tape:
                y_pred = model(images, training=True)
                loss = ctc_loss_fn(sparse_labels, y_pred)
            
            # Backprop
            gradients = tape.gradient(loss, model.trainable_weights)
            optimizer.apply_gradients(zip(gradients, model.trainable_weights))
            
            loss_val = float(loss.numpy()) if hasattr(loss, 'numpy') else float(loss)
            epoch_loss += loss_val
            batch_count += 1
            
            if batch_count % 10 == 0:
                print(f"  Batch {batch_count}: Loss = {loss_val:.4f}")
        
        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"  Epoch Loss: {float(avg_loss):.4f}\n")
    
    # Save model in SavedModel format
    saved_model_path = os.path.join(model_dir, "saved_model")
    model.save(saved_model_path)
    print(f"\n[✓] Model saved to {saved_model_path}")
    
    # Also save as H5 for compatibility
    weights_path = os.path.join(model_dir, "weights.h5")
    model.save_weights(weights_path)
    print(f"[✓] Weights saved to {weights_path}")
    
    # Save model as complete H5 file
    h5_path = os.path.join(model_dir, "model.h5")
    model.save(h5_path, save_format='h5')
    print(f"[✓] Full model saved to {h5_path}")
    
    # Test the model
    print("\n[*] Testing model on sample predictions...")
    test_image = np.random.rand(1, IMG_HEIGHT, IMG_WIDTH, 1).astype(np.float32)
    prediction = model(test_image, training=False)
    print(f"  Sample prediction shape: {prediction.shape}")
    print(f"[✓] Model is ready for inference!")


def train_htr_model_iam(
    model_dir: str,
    train_path: str,
    batch_size: int = 8,
    epochs: int = 10,
    learning_rate: float = 0.0001,
    limit: int = 0,
    resume: bool = False,
    augment: bool = False,
) -> None:
    """Train the HTR model on IAM Kaggle parquet dataset."""
    print("[*] Initializing IAM Kaggle training...")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train parquet not found: {train_path}")

    os.makedirs(model_dir, exist_ok=True)

    df_full = pd.read_parquet(train_path)
    dataset_vocab = build_vocab_from_texts(df_full["text"].astype(str).tolist())

    df = df_full
    if limit > 0:
        df = df_full.head(limit)
    vocab = dataset_vocab

    # Keep existing vocabulary on resume to avoid model/vocab mismatch.
    if resume and os.path.exists(os.path.join(model_dir, "vocab.txt")):
        try:
            existing_vocab = load_vocab(model_dir)
            if existing_vocab:
                vocab = existing_vocab
                print(f"[*] Using existing vocabulary for resume: {len(vocab)} characters")
        except Exception as e:
            print(f"[!] Could not load existing vocab, falling back to dataset vocab: {e}")

    save_vocab(vocab, model_dir)
    print(f"[*] Vocabulary saved: {len(vocab)} characters")

    num_classes = len(vocab) + 1  # +1 for CTC blank
    model = build_htr_model(num_classes)
    print("[*] Model architecture created")

    # Load weights if resuming
    if resume:
        weights_path = os.path.join(model_dir, "weights.h5")
        if os.path.exists(weights_path):
            print(f"[*] Resuming training - loading weights from {weights_path}")
            try:
                model.load_weights(weights_path)
                print("[*] Weights loaded successfully")
            except Exception as e:
                print(f"[!] Could not load weights: {e}")
                print("[!] Starting from scratch with current vocabulary")
        else:
             print(f"[!] No weights found at {weights_path}, starting from scratch")

    print(model.summary())

    def ctc_loss_fn(y_true, y_pred):
        """CTC loss - y_true is sparse tensor. Compute label lengths from dense
        view but pass the original sparse labels into tf.nn.ctc_loss."""
        batch_size = tf.shape(y_pred)[0]
        input_length = tf.shape(y_pred)[1]

        y_true_dense = tf.sparse.to_dense(y_true, default_value=-1)
        label_lengths = tf.reduce_sum(
            tf.cast(tf.greater_equal(y_true_dense, 0), tf.int32),
            axis=1,
        )
        input_lengths = tf.fill([batch_size], input_length)

        loss = tf.nn.ctc_loss(
            labels=y_true,
            logits=y_pred,
            label_length=label_lengths,
            logit_length=input_lengths,
            logits_time_major=False,
            blank_index=num_classes - 1,
        )
        return tf.reduce_mean(loss)

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=ctc_loss_fn)
    print("[*] Model compiled with CTC loss")

    dataloader = IamKaggleDataloader(df, vocab, shuffle=True, augment=augment)

    print(f"[*] Starting IAM training ({epochs} epochs, batch_size={batch_size})...\n")
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")

        epoch_loss = 0.0
        batch_count = 0

        for images, flat_labels, input_lengths, label_lengths in dataloader.batch_generator(
            batch_size=batch_size,
            epochs=1,
        ):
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
            batch_count += 1

            if batch_count % 50 == 0:
                print(f"  Batch {batch_count}: Loss = {loss_val:.4f}")

        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"  Epoch Loss: {float(avg_loss):.4f}\n")

    saved_model_path = os.path.join(model_dir, "saved_model")
    model.save(saved_model_path)
    print(f"\n[OK] Model saved to {saved_model_path}")

    weights_path = os.path.join(model_dir, "weights.h5")
    model.save_weights(weights_path)
    print(f"[OK] Weights saved to {weights_path}")

    h5_path = os.path.join(model_dir, "model.h5")
    model.save(h5_path, save_format="h5")
    print(f"[OK] Full model saved to {h5_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train CNN+LSTM+CTC model for handwritten text recognition")
    parser.add_argument("--model-dir", default="htr_model", help="Directory to save model")
    parser.add_argument(
        "--dataset-type",
        default="synthetic",
        choices=["synthetic", "iam_kaggle"],
        help="Dataset type to train on",
    )
    parser.add_argument("--num-samples", type=int, default=500, help="Number of synthetic samples")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument(
        "--train-parquet",
        default=r"f:\handwritten\data\iam_kaggle\train\train.parquet",
        help="IAM Kaggle train parquet path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of training samples (0 = all)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume training from existing weights")
    parser.add_argument("--augment", action="store_true", help="Enable data augmentation")
    
    args = parser.parse_args()
    
    try:
        if args.dataset_type == "iam_kaggle":
            train_htr_model_iam(
                model_dir=args.model_dir,
                train_path=args.train_parquet,
                batch_size=args.batch_size,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                limit=args.limit,
                resume=args.resume,
                augment=args.augment,
            )
        else:
            train_htr_model(
                model_dir=args.model_dir,
                num_samples=args.num_samples,
                batch_size=args.batch_size,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
            )
        print("\n[OK] Training completed successfully!")
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
