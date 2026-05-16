import pandas as pd
import io
from PIL import Image
from htr.predict import HTRPredictor


def get_image_bytes(row) -> bytes:
    image_obj = row.get("image")
    if isinstance(image_obj, dict) and image_obj.get("bytes"):
        return image_obj["bytes"]

    flat_bytes = row.get("image.bytes")
    if isinstance(flat_bytes, (bytes, bytearray)):
        return bytes(flat_bytes)

    return b""


# Load test data
df = pd.read_parquet('data/iam_kaggle/test/test.parquet')
predictor = HTRPredictor('htr_model')

# Test on first 10 samples
print("Sample predictions:")
for i, (idx, row) in enumerate(df.head(10).iterrows()):
    ref = str(row["text"]).strip().lower()
    image_bytes = get_image_bytes(row)

    if not image_bytes:
        print(f"{i}: Skipped (no image bytes)")
        continue
    
    image = Image.open(io.BytesIO(image_bytes))
    pred = predictor.predict(image).strip().lower()
    match = "✓" if pred == ref else "✗"
    print(f"{i} {match} Ref: '{ref}' | Pred: '{pred}'")
    
    if i >= 9:
        break
