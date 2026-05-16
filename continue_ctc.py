import os
from io import BytesIO

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from htr.dataset import IamKaggleDataloader
from htr.model import build_htr_model, load_vocab
from htr.predict import HTRPredictor


MODEL_DIR = "htr_model"
PARQUET = "data/iam_kaggle/train/train.parquet"
BATCH_SIZE = 8
EPOCHS = 2
LR = 5e-5
LIMIT = 1500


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


def load_sample_rows(parquet_path: str, limit: int = 3):
    df = pd.read_parquet(parquet_path)
    rows = []
    for _, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        image_field = row.get("image")
        image_bytes = None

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

    model = build_htr_model(num_classes, dropout_rate=0.0, l2_reg=0.0)
    weights_path = os.path.join(MODEL_DIR, "weights.h5")
    if os.path.exists(weights_path):
        try:
            model.load_weights(weights_path)
            print("Loaded weights from", weights_path)
        except Exception as exc:
            print("Warning: could not load weights:", exc)
    else:
        print("No weights found at", weights_path)

    print("Preparing dataloader...")
    df = pd.read_parquet(PARQUET)
    if LIMIT > 0:
        df = df.head(LIMIT)
    dataloader = IamKaggleDataloader(df, vocab, shuffle=True, augment=False)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LR)

    print(f"Starting CTC fine-tuning: {EPOCHS} epochs, LR={LR}")
    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")
        epoch_loss = 0.0
        batch_count = 0

        for images, flat_labels, input_lengths, label_lengths in dataloader.batch_generator(batch_size=BATCH_SIZE, epochs=1):
            sparse_labels = tf.RaggedTensor.from_row_lengths(
                tf.cast(flat_labels, tf.int32),
                tf.cast(label_lengths, tf.int32),
            ).to_sparse()

            with tf.GradientTape() as tape:
                y_pred = model(images, training=True)
                loss = ctc_loss_fn(sparse_labels, y_pred, blank_index=blank_index)

            grads = tape.gradient(loss, model.trainable_weights)
            grads, _ = tf.clip_by_global_norm(grads, 5.0)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))

            loss_val = float(loss.numpy())
            epoch_loss += loss_val
            batch_count += 1

            if batch_count % 50 == 0:
                probs = tf.nn.softmax(y_pred, axis=-1).numpy()
                blank_probs = probs[..., blank_index]
                print(f"  Batch {batch_count}: Loss={loss_val:.4f}, mean_blank={float(np.mean(blank_probs)):.4f}")

        avg = epoch_loss / max(1, batch_count)
        print(f"  Epoch {epoch} avg loss: {avg:.4f}")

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
