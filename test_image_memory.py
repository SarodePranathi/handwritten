#!/usr/bin/env python
"""
Test image memory system - verify corrections are reflected when same image is uploaded again.
"""

import os
import sys
import sqlite3
from PIL import Image, ImageDraw, ImageFont
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import compute_ahash, hamming_distance, OCR_HASH_SIZE, OCR_HASH_THRESHOLD, DATABASE_PATH

def create_test_image(text: str, variation: float = 0.0) -> Image.Image:
    """Create a test image with optional variation."""
    img = Image.new("L", (512, 64), color=255)
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 40)
    except:
        font = ImageFont.load_default()
    
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = max(5, (512 - text_width) // 2)
    y = max(5, (64 - text_height) // 2)
    
    # Add slight noise for variation
    if variation > 0:
        img_array = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, variation, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255)
        img = Image.fromarray(np.uint8(img_array))
        draw = ImageDraw.Draw(img)
    
    draw.text((x, y), text, fill=0, font=font)
    return img

print("[*] Testing Image Memory System")
print("=" * 60)

# Create two versions of the same image
print("\n[1] Creating test images...")
img1 = create_test_image("Hello", variation=0)
img2 = create_test_image("Hello", variation=5)  # Slightly noisy version

# Compute their hashes
print("[2] Computing perceptual hashes...")
hash_size = max(4, OCR_HASH_SIZE)
hash1 = compute_ahash(img1, hash_size)
hash2 = compute_ahash(img2, hash_size)
print(f"    Image 1 hash: {hash1:064b} ({hash1:0{hash_size*hash_size//4}x})")
print(f"    Image 2 hash: {hash2:064b} ({hash2:0{hash_size*hash_size//4}x})")

# Compute Hamming distance
distance = hamming_distance(hash1, hash2)
print(f"\n[3] Hamming distance: {distance}/64")
print(f"    Threshold: {OCR_HASH_THRESHOLD}")

if distance <= OCR_HASH_THRESHOLD:
    print(f"    ✓ Images are considered SIMILAR (within threshold)")
else:
    print(f"    ✗ Images are NOT similar (above threshold)")

# Test database storage
print("\n[4] Testing database storage...")
try:
    conn = sqlite3.connect(DATABASE_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS image_memory_test (
            id INTEGER PRIMARY KEY,
            image_hash TEXT,
            hash_bits INTEGER,
            corrected_text TEXT,
            created_at TEXT
        )
    """)
    
    hash_bits = hash_size * hash_size
    hash_hex = f"{hash1:0{hash_bits // 4}x}"
    
    conn.execute(
        "INSERT INTO image_memory_test (image_hash, hash_bits, corrected_text, created_at) VALUES (?, ?, ?, ?)",
        (hash_hex, hash_bits, "Hello Corrected", "2026-02-18T14:00:00")
    )
    conn.commit()
    print(f"    ✓ Stored hash in database: {hash_hex}")
    
    # Simulate lookup
    print("\n[5] Simulating memory lookup...")
    rows = conn.execute("SELECT image_hash, corrected_text FROM image_memory_test").fetchall()
    
    for row in rows:
        stored_hash = int(row[0], 16)
        stored_text = row[1]
        lookup_distance = hamming_distance(hash2, stored_hash)
        
        print(f"    Lookup distance: {lookup_distance}/64")
        
        if lookup_distance <= OCR_HASH_THRESHOLD:
            print(f"    ✓ MATCH FOUND! Returning: '{stored_text}'")
        else:
            print(f"    ✗ No match (distance too large)")
    
    conn.close()
    
except Exception as e:
    print(f"    ✗ Error: {e}")

print("\n" + "=" * 60)
print("[✓] Image Memory System Test Complete")
print("\nHow it works:")
print("  1. User uploads image ('Hello') → gets prediction")
print("  2. User corrects to 'Hello Corrected' → saves")
print("  3. Image hash + correction stored in image_memory table")
print("  4. User uploads similar image again")
print("  5. System finds hash match")
print("  6. Returns 'Hello Corrected' directly (no HTR/OCR needed)")
print("\nThis ensures corrections are reflected immediately!")
