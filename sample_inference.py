import pandas as pd
from PIL import Image
from htr.predict import HTRPredictor
from htr.dataset import _bytes_to_image_array

PARQUET = 'data/iam_kaggle/train/train.parquet'

print('Loading parquet...')
df = pd.read_parquet(PARQUET)
rows = []
for _, r in df.iterrows():
    text = str(r.get('text','')).strip()
    image_field = r.get('image')
    if isinstance(image_field, dict):
        img_bytes = image_field.get('bytes')
    else:
        img_bytes = r.get('image.bytes') if 'image.bytes' in r else r.get('image')
    if not text or not img_bytes:
        continue
    rows.append((img_bytes, text))
    if len(rows) >= 2:
        break

if len(rows) < 1:
    raise SystemExit('No valid samples')

predictor = HTRPredictor('htr_model')

for i, (b, text) in enumerate(rows):
    print(f'--- Sample {i} ---')
    # build PIL image
    from io import BytesIO
    im = Image.open(BytesIO(b)).convert('RGB')
    pred, score = predictor.predict_with_score(im)
    print('GT :', text)
    print('Pred:', pred)
    print('Score:', score)
    print()
