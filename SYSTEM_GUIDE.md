## Handwritten Text Recognition with Active Learning

A complete web-based system for recognizing handwritten text using **CNN + LSTM + CTC**, with **active learning** that improves from user corrections.

---

## 🚀 How It Works

### Upload & Recognition Flow

```
1. User uploads image
   ↓
2. System checks IMAGE MEMORY first (perceptual hash lookup)
   → If found similar image with user correction → Return corrected text
   ↓
3. If no memory match, run HTR prediction (CNN+LSTM+CTC)
   → If successful → Return prediction
   ↓
4. If HTR fails, fall back to Tesseract OCR
   → Return OCR result
   ↓
5. Display text to user
```

### User Makes Corrections

```
1. User edits text in textarea
   ↓
2. Clicks "Save Corrections"
   ↓
3. Correction saved to database:
   - Store image perceptual hash (ahash)
   - Store original image
   - Store corrected text
   ↓
4. Active Learning triggers (background):
   - Accumulate corrections (need 3+ for retrain)
   - Retrain model on correction pairs
   - Update model weights
   ↓
5. Next time similar image uploaded:
   - Image hash lookup finds it
   - Returns MEMORIZED CORRECTION directly
```

---

## ✅ Key Features

### Image Memory System

**Perceptual Hashing (aHash)**
- Creates fingerprint of images based on content, not pixels
- Two almost-identical images have similar hashes
- Hamming distance measures similarity (0 = identical, 64 = completely different)
- Threshold: 10 (finds truly similar images)

**Memory Priority**
- Memory corrections looked up FIRST before any prediction
- If user corrected image before → corrected text returned immediately
- Fast and accurate for repeated handwriting styles

### Active Learning

**Automatic Model Improvement**
- Every correction is logged
- After 3+ corrections accumulate, model retrains in background
- Model learns from correction pairs: (original_image) → (corrected_text)
- Very low learning rate (0.00001) for fine-tuning without forgetting

**Status Dashboard**
- Shows corrections accumulated
- Shows when last retrain happened
- Manual retrain button available
- Auto-updates every 10 seconds

---

## 🔧 Configuration

### Environment Variables

```bash
# Switch between backends
export OCR_BACKEND=htr              # Use CNN+LSTM+CTC (default)
export OCR_BACKEND=tesseract        # Use Tesseract only

# Active Learning
export ACTIVE_LEARNING_ENABLED=1    # Enable (default)
export ACTIVE_LEARNING_ENABLED=0    # Disable

# Image Memory
export OCR_HASH_SIZE=8              # Hash dimension (default)
export OCR_HASH_THRESHOLD=10        # Max Hamming distance (default)

# Tesseract fallback
export OCR_LANG=eng                 # Language (default)
export OCR_PSM=3                    # Page segmentation mode
```

### Adjust Sensitivity

**Stricter matching** (fewer false positives):
```bash
export OCR_HASH_THRESHOLD=5  # Only very similar images
```

**Looser matching** (more matches):
```bash
export OCR_HASH_THRESHOLD=15  # Even somewhat different images
```

---

## 📊 Database Schema

### `corrections` table
```sql
id, history_id, user_id, original_text, corrected_text, created_at
```
Stores every text correction users make.

### `image_memory` table
```sql
id, image_hash, hash_bits, corrected_text, created_at
```
Stores perceptual hashes and their corrected text for quick lookup.

### `model_retraining_log` table
```sql
id, timestamp, num_corrections, epochs, notes
```
Logs when model was retrained and on how many corrections.

---

## 🎯 Workflow Example

**Step 1: User uploads handwritten note**
```
Upload image → HTR predicts "Helo" (typo)
```

**Step 2: User corrects text**
```
Edit to "Hello" → Click "Save Corrections"
```

**Step 3: System learns**
```
- Store: image_hash + "Hello" in image_memory
- Log: correction in corrections table  
- Trigger: background retraining (if 3+ corrections)
```

**Step 4: User uploads similar image**
```
Upload similar image
→ System computes hash
→ Finds match in image_memory
→ Returns "Hello" directly!
```

---

## 📈 Accuracy Improvement

### Without Active Learning
- HTR: ~30% accuracy (synthetic data only)
- Tesseract fallback: ~70% for clean text

### With Active Learning (after corrections)
- Memory lookup: 100% (exact matches)
- Retraining: Model improves on patterns it was wrong about
- Continuous improvement as users provide corrections

---

## 🛠️ Training the Model

The model is **already trained** and saved:
- `htr_model/weights.h5` — Trained weights
- `htr_model/saved_model/` — Full model directory
- `htr_model/vocab.txt` — Character vocabulary

### To retrain with more data:

```bash
# Generate synthetic data + train
python train_model.py --num-samples 1000 --epochs 10 --batch-size 16

# Options:
# --model-dir: where to save (default: htr_model)
# --num-samples: synthetic samples to generate
# --batch-size: training batch size
# --epochs: training epochs
# --learning-rate: optimizer learning rate
```

### To use real handwritten dataset:

Edit `htr/dataset.py` and implement `load_iam_dataset()` or similar:
```python
def load_iam_dataset():
    """Load IAM Handwriting Database"""
    # Download from: https://fki.tic.hh.uni-hamburg.de/databases/iam-handwriting-database/
    # Parse XML/text pairs
    # Return list of (image_path, text) tuples
    pass
```

---

## 🚀 Quick Start

**1. Install dependencies**
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Run the app**
```bash
python app.py
```

**3. Open in browser**
```
http://localhost:5000
```

**4. Register and start uploading!**

---

## 📝 API Endpoints

### `/upload` (POST)
Upload image for OCR
```json
{
  "text": "recognized text",
  "history_id": 123,
  "created_at": "2026-02-18T14:00:00"
}
```

### `/history/<id>/update` (POST)
Save corrected text
```json
{"text": "corrected text"}
```

Triggers active learning retraining in background.

### `/api/model-status` (GET)
Get current model and learning status
```json
{
  "backend": "htr",
  "active_learning_enabled": true,
  "corrections_accumulated": 5,
  "should_retrain": true,
  "last_retrain": {
    "timestamp": "2026-02-18T14:30:00",
    "num_corrections": 3,
    "epochs": 1
  }
}
```

### `/api/retrain` (POST)
Manually trigger model retraining
```json
{
  "ok": true,
  "message": "Retraining started"
}
```

---

## 🎓 How Image Memory Works

### Step 1: Compute Hash
```python
image = Image.open("handwriting.jpg")
hash = compute_ahash(image, hash_size=8)
# Result: integer representing 64-bit perceptual fingerprint
```

### Step 2: Store in Database
```sql
INSERT INTO image_memory (image_hash, hash_bits, corrected_text)
VALUES ('a1b2c3d4e5f6g7h8', 64, 'Hello World')
```

### Step 3: Lookup on Upload
```python
current_hash = compute_ahash(new_image, hash_size=8)
for stored_hash in database:
    distance = hamming_distance(current_hash, stored_hash)
    if distance <= 10:  # Similar enough
        return stored_corrected_text
```

---

## 🔍 Debugging

### Check console logs when uploading:
```
[Memory] Found similar image correction (distance: 3): "Hello"
[HTR] Model prediction: "Helo"
[Tesseract] OCR result: "Helo"
```

### Check database:
```bash
sqlite3 app.db "SELECT * FROM image_memory LIMIT 5;"
sqlite3 app.db "SELECT * FROM corrections LIMIT 5;"
sqlite3 app.db "SELECT * FROM model_retraining_log;"
```

### View model status in UI:
- Dashboard shows active learning status
- Corrections counter
- Last retrain timestamp

---

## 🤖 Model Architecture

**CNN + LSTM + CTC**

```
Input: 64×512 grayscale image
  ↓
CNN Layers (5):
  - Conv 64 filters → MaxPool
  - Conv 128 filters → MaxPool
  - Conv 256 filters (×2) → MaxPool
  - Conv 512 filters → BatchNorm → MaxPool
  ↓
Reshape to sequence: 128 timesteps × 2048 features
  ↓
Dense: 256 units
  ↓
BiLSTM Layers (×2): 128 units each
  ↓
Dense Output: 70 character logits
  ↓
CTC Decoder: Converts logits to text
```

**Total Parameters:** 3.5M  
**Vocabulary:** 70 characters (a-z A-Z 0-9 punctuation)

---

## ⚠️ Known Limitations

1. **Model accuracy**: Trained only on synthetic data (30% baseline), improves as users correct
2. **Image Quality**: Works best with clear black text on white background
3. **No language model**: Predicts character by character without semantic understanding
4. **Retraining**: Happens automatically but blocks nothing (background task)

---

## 🎯 Future Improvements

- [ ] Multi-language support
- [ ] Real dataset training (IAM, RIMES)
- [ ] Semantic post-processing (word error correction)
- [ ] GPU acceleration
- [ ] Batch processing API
- [ ] Model versioning (keep multiple checkpoint generations)
- [ ] A/B testing different models
- [ ] Export corrections for dataset augmentation

---

## 📄 License

This project demonstrates CNN+LSTM+CTC for handwritten text recognition with active learning.

Created: Feb 2026
