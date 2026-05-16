from htr.predict import HTRPredictor
import numpy as np
from PIL import Image

# Load predictor
predictor = HTRPredictor('htr_model')

# Create simple test images
test_images = []
for i in range(3):
    img = Image.new('L', (512, 64), color=200)
    test_images.append(img)

print('[Model Test]')
for i, img in enumerate(test_images):
    pred = predictor.predict(img)
    print(f'Sample {i+1}: "{pred}"')
print('[Done]')
