import os
from io import BytesIO

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from htr.dataset import IamKaggleDataloader
from htr.model import IMG_WIDTH, build_htr_model, load_vocab
from htr.predict import HTRPredictor


MODEL_DIR = "htr_model"
PARQUET = "data/iam_kaggle/train/train.parquet"
BATCH_SIZE = 8
EPOCHS = 1
LR = 1e-5
LIMIT = 1500
CE_WEIGHT = 0.2
GRAD_CLIP_NORM = 5.0
LABEL_SMOOTHING = 0.1
DROPOUT_RATE = 0.1


def ctc_loss_fn(y_true, y_pred, blank_index: int):
    batch_size = tf.shape(y_pred)[0]
    input_length = tf.shape(y_pred)[1]
    y_true_dense = tf.sparse.to_dense(y_true, default_value=-1)
    label_lengths = tf.reduce_sum(tf.cast(tf.greater_equal(y_true_dense, 0), tf.int32), axis=1)
    input_lengths = tf.fill([batch_size], input_length)
    loss = tf.nn.ctc_loss(
        labels=y_true,
        logits=y_pred,
        label_length=label_lengths,
        logit_length=input_lengths,
        logits_time_major=False,
        blank_index=blank_index,
    )
    return tf.reduce_mean(loss)


def pad_ce_labels(flat_labels, label_lengths, batch_size_actual, time_steps):
    padded_labels = np.full((batch_size_actual, time_steps), -1, dtype=np.int32)
    offset = 0
    for row_index, label_length in enumerate(label_lengths):
        length = int(label_length)
        row_labels = flat_labels[offset : offset + length]
        offset += length
        padded_labels[row_index, : min(length, time_steps)] = row_labels[:time_steps]
    return tf.constant(padded_labels, dtype=tf.int32)


def ce_loss_fn(y_true_indices, y_pred, num_classes):
    """CE loss with label smoothing: y_true_indices has shape (batch, time), values in [0, num_classes) or -1 for padding."""
    mask = tf.cast(y_true_indices >= 0, tf.float32)
    y_true_safe = tf.where(y_true_indices < 0, 0, y_true_indices)
    y_true_onehot = tf.one_hot(y_true_safe, num_classes)
    
    # Apply label smoothing
    y_true_smooth = y_true_onehot * (1.0 - LABEL_SMOOTHING) + (LABEL_SMOOTHING / float(num_classes))
    
    # Compute CCE loss
    loss = tf.keras.losses.categorical_crossentropy(y_true_smooth, y_pred, from_logits=True)
    
    # Apply mask to ignore padding
    return tf.reduce_sum(loss * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


def load_sample_rows(parquet_path: str, limit: int = 3):
    df = pd.read_parquet(parquet_path)
    rows = []
    for _, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        image_field = row.get("image")
        if isinstance(image_field, dict):
            image_bytes = image_field.get("bytes")
        elif hasattr(row, "index") and "image.bytes" in row.index:
            image_bytes = row.get("image.bytes")
        else:
            image_bytes = image_field

        if not text or not image_bytes:
            continue

        rows.append((image_bytes, text))
        if len(rows) >= limit:
            break

    return rows


def main():
    print("Loading vocab and model...")
    vocab = load_vocab(MODEL_DIR)
    num_classes = len(vocab) + 1
    blank_index = num_classes - 1

    model = build_htr_model(num_classes, dropout_rate=DROPOUT_RATE, l2_reg=0.0)
    weights_path = os.path.join(MODEL_DIR, "weights.h5")
    if os.path.exists(weights_path):
        model.load_weights(weights_path)
        print("Loaded weights from", weights_path)
    else:
        raise FileNotFoundError(f"Missing weights file: {weights_path}")

    df = pd.read_parquet(PARQUET)
    if LIMIT > 0:
        df = df.head(LIMIT)
    dataloader = IamKaggleDataloader(df, vocab, shuffle=True, augment=False)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LR)

    print(f"Starting hybrid fine-tuning: epochs={EPOCHS}, lr={LR}, ce_weight={CE_WEIGHT}")
    time_steps = IMG_WIDTH // 4
    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")
        epoch_total = 0.0
        epoch_ctc = 0.0
        epoch_ce = 0.0
        batch_count = 0

        for images, flat_labels, input_lengths, label_lengths in dataloader.batch_generator(batch_size=BATCH_SIZE, epochs=1):
            batch_size_actual = images.shape[0]
            ce_targets = pad_ce_labels(flat_labels, label_lengths, batch_size_actual, time_steps)
            sparse_labels = tf.RaggedTensor.from_row_lengths(
                tf.cast(flat_labels, tf.int32),
                tf.cast(label_lengths, tf.int32),
            ).to_sparse()

            with tf.GradientTape() as tape:
                logits = model(images, training=True)
                ctc_loss = ctc_loss_fn(sparse_labels, logits, blank_index=blank_index)
                ce_loss = ce_loss_fn(ce_targets, logits, num_classes=num_classes)
                total_loss = ctc_loss + (CE_WEIGHT * ce_loss)

            grads = tape.gradient(total_loss, model.trainable_weights)
            grads, _ = tf.clip_by_global_norm(grads, GRAD_CLIP_NORM)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))

            total_val = float(total_loss.numpy())
            ctc_val = float(ctc_loss.numpy())
            ce_val = float(ce_loss.numpy())
            epoch_total += total_val
            epoch_ctc += ctc_val
            epoch_ce += ce_val
            batch_count += 1

            if batch_count % 50 == 0:
                probs = tf.nn.softmax(logits, axis=-1).numpy()
                blank_prob = float(np.mean(probs[..., blank_index]))
                print(
                    f"  Batch {batch_count}: total={total_val:.4f}, ctc={ctc_val:.4f}, "
                    f"ce={ce_val:.4f}, blank={blank_prob:.4f}"
                )

        denom = max(1, batch_count)
        print(
            f"  Epoch {epoch} avg total={epoch_total / denom:.4f}, "
            f"ctc={epoch_ctc / denom:.4f}, ce={epoch_ce / denom:.4f}"
        )

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_weights(os.path.join(MODEL_DIR, "weights.h5"))
    model.save(os.path.join(MODEL_DIR, "model.h5"), include_optimizer=False)
    model.save(os.path.join(MODEL_DIR, "saved_model"), include_optimizer=False)
    print("Saved updated model artifacts to htr_model/")

    print("\nRunning inference on 3 samples...")
    predictor = HTRPredictor(MODEL_DIR)
    for i, (image_bytes, gt) in enumerate(load_sample_rows(PARQUET, limit=3), start=1):
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        pred, score = predictor.predict_with_score(image)
        print(f"--- Sample {i} ---")
        print("GT:", gt)
        print("Pred:", pred)
        print("Score:", score)

    print("Done.")


if __name__ == "__main__":
    main()