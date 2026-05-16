import os
import io
import shutil
import pandas as pd
from PIL import Image
import numpy as np

# Mocking the missing parts for the test if needed, or import if possible
# Since we need to test AugmentationPipeline, let's import it directly
try:
    from htr.dataset import AugmentationPipeline
except ImportError:
    import sys
    sys.path.append(os.getcwd())
    from htr.dataset import AugmentationPipeline

def test_augmentation_visual():
    print("Testing AugmentationPipeline...")
    
    # Create output directory
    output_dir = "test_augmentations"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    # Create a dummy image (white background with black text)
    img = Image.new('L', (512, 64), color=255)
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except:
        font = ImageFont.load_default()
        
    draw.text((50, 10), "Hello World", fill=0, font=font)
    
    # Save original
    img.save(os.path.join(output_dir, "original.png"))
    
    pipeline = AugmentationPipeline()
    
    # Generate 10 augmented versions
    for i in range(10):
        # We need to copy because augment modifies or returns new
        aug_img = pipeline.augment(img.copy())
        aug_img.save(os.path.join(output_dir, f"aug_{i}.png"))
        
    print(f"Saved original and 10 augmented images to {output_dir}/")
    print("Please inspect them manually.")

if __name__ == "__main__":
    test_augmentation_visual()
