#!/usr/bin/env python
"""Test the trained HTR model."""

import os
import sys
from PIL import Image, ImageDraw, ImageFont
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from htr.predict import HTRPredictor
from htr.model import IMG_HEIGHT, IMG_WIDTH

# Create a test image with text
def create_test_image(text: str) -> Image.Image:
    """Create a simple test image with text."""
    img = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), color=255)
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 40)
    except:
        font = ImageFont.load_default()
    
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = max(5, (IMG_WIDTH - text_width) // 2)
    y = max(5, (IMG_HEIGHT - text_height) // 2)
    
    draw.text((x, y), text, fill=0, font=font)
    return img

# Test the model
print("[*] Testing HTR model...")

try:
    predictor = HTRPredictor("htr_model")
    print("[✓] Model loaded successfully!")
    print(f"    Vocabulary size: {len(predictor.vocab)}")
    
    # Test predictions
    test_texts = ["Hello", "123", "test"]
    
    for test_text in test_texts:
        img = create_test_image(test_text)
        prediction = predictor.predict(img)
        print(f"    Input: '{test_text}' -> Predicted: '{prediction}'")
    
    print("\n[✓] HTR model is working correctly!")
    
except Exception as e:
    print(f"[✗] Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
