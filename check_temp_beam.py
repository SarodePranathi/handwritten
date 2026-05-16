from io import BytesIO

import pandas as pd
from PIL import Image

from htr.predict import HTRPredictor


def main():
    df = pd.read_parquet('data/iam_kaggle/train/train.parquet')
    predictor = HTRPredictor('htr_model', temperature=1.5, beam_width=10)
    rows = []

    for _, row in df.iterrows():
        text = str(row.get('text', '')).strip()
        image_field = row.get('image')
        if isinstance(image_field, dict):
            image_bytes = image_field.get('bytes')
        elif 'image.bytes' in row.index:
            image_bytes = row.get('image.bytes')
        else:
            image_bytes = image_field

        if not text or not image_bytes:
            continue

        rows.append((image_bytes, text))
        if len(rows) >= 3:
            break

    for index, (image_bytes, gt) in enumerate(rows, start=1):
        image = Image.open(BytesIO(image_bytes)).convert('RGB')
        pred, score = predictor.predict_with_score(image)
        print(f'{index}. GT: {gt}')
        print(f'   Pred: {pred}')
        print(f'   Score: {score}')


if __name__ == '__main__':
    main()
