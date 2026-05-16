"""
NEW TRAINING STRATEGY: Pre-train with CE, then fine-tune with CTC

This two-phase approach:
1. Phase 1: Train with simple categorical crossentropy (model learns basic features)
2. Phase 2: Fine-tune with CTC loss (model learns alignment)

This avoids CTC collapse because the model starts with reasonable weights.
"""
import os
import sys
import numpy as np
import tensorflow as tf
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from htr.model import build_htr_model, save_vocab, load_vocab, IMG_HEIGHT, IMG_WIDTH
from htr.dataset import IamKaggleDataloader, build_vocab_from_texts


def train_with_phase1_ce_phase2_ctc(
    model_dir: str,
    train_path: str,
    batch_size: int = 8,
    phase1_epochs: int = 2,  # Shortened to 2 epochs (break randomness, then move to CTC)
    phase2_epochs: int = 5,
    learning_rate_phase1: float = 1e-3,  # Higher for CE
    learning_rate_phase2: float = 1e-4,  # Lower for CTC fine-tuning
    gradient_clip_norm: float = 5.0,  # Prevent exploding gradients
    limit: int = 0,
    augment: bool = False,
) -> None:
    """Two-phase training: CE pre-training, then CTC fine-tuning."""
    print("[*] Initializing two-phase IAM training...")
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train parquet not found: {train_path}")
    
    os.makedirs(model_dir, exist_ok=True)
    
    # Load dataset
    df_full = pd.read_parquet(train_path)
    dataset_vocab = build_vocab_from_texts(df_full["text"].astype(str).tolist())
    df = df_full.head(limit) if limit > 0 else df_full
    vocab = dataset_vocab
    
    # Load or save vocab
    if os.path.exists(os.path.join(model_dir, "vocab.txt")):
        try:
            vocab = load_vocab(model_dir)
            print(f"[*] Using existing vocabulary: {len(vocab)} characters")
        except Exception as e:
            print(f"[!] Could not load existing vocab: {e}")
    else:
        save_vocab(vocab, model_dir)
        print(f"[*] Vocabulary saved: {len(vocab)} characters")
    
    num_classes = len(vocab) + 1  # +1 for CTC blank
    blank_index = num_classes - 1
    model = build_htr_model(num_classes, dropout_rate=0.0, l2_reg=0.0)
    print("[*] Model architecture created")
    print(model.summary())
    
    # Initialize blank bias negative to reduce early collapse
    final_dense_layer = model.get_layer('logits')
    if final_dense_layer is not None:
        # Set blank index bias to -2.0 (makes blank probability low initially)
        current_bias = final_dense_layer.bias.numpy().copy()
        current_bias[blank_index] = -2.0
        final_dense_layer.bias.assign(current_bias)
        print(f"[*] Initialized blank bias (index {blank_index}) to -2.0")
    
    dataloader = IamKaggleDataloader(df, vocab, shuffle=True, augment=augment)
    
    # ============ PHASE 1: Categorical Crossentropy Pre-training ============
    print("\n" + "="*60)
    print("PHASE 1: Categorical Crossentropy Pre-training")
    print("="*60)
    
    def ce_loss_fn(y_true, y_pred):
        """Simple CE loss for phase 1: predict character at each timestep independently"""
        # y_true: (batch, T) with values in [0, num_classes) and -1 for padding
        # y_pred: (batch, T, vocab_size) logits
        
        # Replace negative labels (padding) with 0 temporarily (they'll be masked anyway)
        y_true_safe = tf.where(y_true < 0, 0, y_true)
        
        # Compute CE loss
        loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=tf.cast(y_true_safe, tf.int32), logits=y_pred
        )
        
        # Mask: keep loss only for non-negative labels
        mask = tf.cast(y_true >= 0, tf.float32)
        
        # Return mean over valid positions
        return tf.reduce_mean(loss * mask)
    
    optimizer_phase1 = tf.keras.optimizers.Adam(learning_rate=learning_rate_phase1)
    model.compile(optimizer=optimizer_phase1, loss=ce_loss_fn)
    
    print(f"[*] Starting Phase 1 ({phase1_epochs} epochs, LR={learning_rate_phase1})...")
    for epoch in range(phase1_epochs):
        print(f"\nPhase 1, Epoch {epoch + 1}/{phase1_epochs}")
        
        epoch_loss = 0.0
        batch_count = 0
        
        for images, flat_labels, input_lengths, label_lengths in dataloader.batch_generator(
            batch_size=batch_size, epochs=1
        ):
            batch_size_actual = images.shape[0]
            T = IMG_WIDTH // 4
            
            # Pad labels to match T (use -1 for padding, not num_classes)
            padded_labels = np.full((batch_size_actual, T), -1, dtype=np.int32)
            idx = 0
            for i, label_len in enumerate(label_lengths):
                for j in range(label_len):
                    if idx < len(flat_labels) and j < T:
                        padded_labels[i, j] = flat_labels[idx]
                        idx += 1
            
            y_true = tf.constant(padded_labels, dtype=tf.int32)
            
            with tf.GradientTape() as tape:
                y_pred = model(images, training=True)
                loss = ce_loss_fn(y_true, y_pred)
            
            grads = tape.gradient(loss, model.trainable_weights)
            # Clip gradients to prevent instability
            grads, grad_norm = tf.clip_by_global_norm(grads, gradient_clip_norm)
            optimizer_phase1.apply_gradients(zip(grads, model.trainable_weights))
            
            loss_val = float(loss.numpy()) if hasattr(loss, 'numpy') else float(loss)
            epoch_loss += loss_val
            batch_count += 1
            
            if batch_count % 50 == 0:
                print(f"  Batch {batch_count}: Loss = {loss_val:.6f}, grad_norm = {grad_norm:.4f}")
        
        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"  Phase 1 Epoch Loss: {float(avg_loss):.6f}")
    
    # Save phase 1 weights
    phase1_weights_path = os.path.join(model_dir, "weights_phase1_ce.h5")
    model.save_weights(phase1_weights_path)
    print(f"\n[✓] Phase 1 weights saved to {phase1_weights_path}")
    
    # ============ PHASE 2: CTC Fine-tuning ============
    print("\n" + "="*60)
    print("PHASE 2: CTC Fine-tuning")
    print("="*60)
    
    def ctc_loss_fn(y_true, y_pred):
        """CTC loss for phase 2: learn alignment"""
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
    
    optimizer_phase2 = tf.keras.optimizers.Adam(learning_rate=learning_rate_phase2)
    model.compile(optimizer=optimizer_phase2, loss=ctc_loss_fn)
    
    print(f"[*] Starting Phase 2 ({phase2_epochs} epochs, LR={learning_rate_phase2})...")
    for epoch in range(phase2_epochs):
        print(f"\nPhase 2, Epoch {epoch + 1}/{phase2_epochs}")
        
        epoch_loss = 0.0
        batch_count = 0
        
        for images, flat_labels, input_lengths, label_lengths in dataloader.batch_generator(
            batch_size=batch_size, epochs=1
        ):
            sparse_labels = tf.RaggedTensor.from_row_lengths(
                tf.cast(flat_labels, tf.int32),
                tf.cast(label_lengths, tf.int32),
            ).to_sparse()
            
            with tf.GradientTape() as tape:
                y_pred = model(images, training=True)
                loss = ctc_loss_fn(sparse_labels, y_pred)
            
            grads = tape.gradient(loss, model.trainable_weights)
            # Clip gradients
            grads, grad_norm = tf.clip_by_global_norm(grads, gradient_clip_norm)
            optimizer_phase2.apply_gradients(zip(grads, model.trainable_weights))
            
            loss_val = float(loss.numpy()) if hasattr(loss, 'numpy') else float(loss)
            epoch_loss += loss_val
            batch_count += 1
            
            # Monitor blank probability (should NOT go to 0.9)
            if batch_count % 50 == 0:
                y_pred_probs = tf.nn.softmax(y_pred, axis=-1).numpy()
                blank_probs = y_pred_probs[..., blank_index]
                mean_blank_prob = float(np.mean(blank_probs))
                print(f"  Batch {batch_count}: Loss = {loss_val:.4f}, grad_norm = {grad_norm:.4f}, blank_prob = {mean_blank_prob:.4f}")
                if mean_blank_prob > 0.8:
                    print(f"    [!] Blank probability high ({mean_blank_prob:.4f}) - collapse risk")
        
        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"  Phase 2 Epoch Loss: {float(avg_loss):.4f}")
    
    # Save final model
    saved_model_path = os.path.join(model_dir, "saved_model")
    model.save(saved_model_path)
    print(f"\n[✓] Model saved to {saved_model_path}")
    
    weights_path = os.path.join(model_dir, "weights.h5")
    model.save_weights(weights_path)
    print(f"[✓] Weights saved to {weights_path}")
    
    h5_path = os.path.join(model_dir, "model.h5")
    model.save(h5_path, save_format='h5')
    print(f"[✓] Full model saved to {h5_path}")
    print("\n[OK] Two-phase training completed!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Two-phase training: CE pre-train, then CTC fine-tune")
    parser.add_argument("--model-dir", default="htr_model", help="Directory to save model")
    parser.add_argument("--train-parquet", default="data/iam_kaggle/train/train.parquet", help="IAM train parquet path")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--phase1-epochs", type=int, default=2, help="Phase 1 (CE) epochs")
    parser.add_argument("--phase2-epochs", type=int, default=5, help="Phase 2 (CTC) epochs")
    parser.add_argument("--learning-rate-phase1", type=float, default=1e-3, help="Phase 1 LR")
    parser.add_argument("--learning-rate-phase2", type=float, default=1e-4, help="Phase 2 LR")
    parser.add_argument("--gradient-clip-norm", type=float, default=5.0, help="Gradient clipping norm")
    parser.add_argument("--limit", type=int, default=0, help="Limit training samples (0=all)")
    parser.add_argument("--augment", action="store_true", help="Enable data augmentation")
    
    args = parser.parse_args()
    
    try:
        train_with_phase1_ce_phase2_ctc(
            model_dir=args.model_dir,
            train_path=args.train_parquet,
            batch_size=args.batch_size,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            learning_rate_phase1=args.learning_rate_phase1,
            learning_rate_phase2=args.learning_rate_phase2,
            gradient_clip_norm=args.gradient_clip_norm,
            limit=args.limit,
            augment=args.augment,
        )
        print("\n[SUCCESS] Training completed successfully!")
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
