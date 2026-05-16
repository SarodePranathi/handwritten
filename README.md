# Handwritten Text Recognition

A beginner-friendly full-stack app that uses Flask and Tesseract OCR to read handwritten text from images.

## Folder structure

```
handwritten/
  app.py
  requirements.txt
  uploads/
  templates/
    index.html
  static/
    css/
      style.css
    js/
      app.js
```

## Prerequisites

- Python 3.9+
- Tesseract OCR installed on your machine
  - Windows: https://github.com/UB-Mannheim/tesseract/wiki
  - macOS: `brew install tesseract`
  - Linux: `sudo apt-get install tesseract-ocr`

If Tesseract is not in your PATH, set it in `app.py` like this:

```python
pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
```

## Run locally

1. Create and activate a virtual environment.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. (Optional) Set a session secret key for user accounts.

```bash
# Windows (PowerShell)
$env:SECRET_KEY = "change-this-in-production"
```

4. Start the server.

```bash
python app.py
```

5. Open http://127.0.0.1:5000 in your browser.

## Better OCR accuracy (optional)

Tesseract accuracy depends heavily on the traineddata file used.

### Use Tesseract "best" English model

1. Download `eng.traineddata` from the official tessdata_best repo:
   https://github.com/tesseract-ocr/tessdata_best
2. Create a local tessdata folder and place the file there:

```
handwritten/
  tessdata/
    eng.traineddata
```

3. Set the environment variable before running the app:

```bash
# Windows (PowerShell)
$env:TESSDATA_DIR = "F:\handwritten\tessdata"

# macOS/Linux
export TESSDATA_DIR="/path/to/handwritten/tessdata"
```

### Use an IAM-trained model

If you have an IAM-trained `*.traineddata` file, place it in `tessdata/` and set:

```bash
# Windows (PowerShell)
$env:OCR_LANG = "iam"
$env:TESSDATA_DIR = "F:\handwritten\tessdata"
```

### Use Telugu (tel)

1. Download `tel.traineddata` from the official tessdata_best repo:
   https://github.com/tesseract-ocr/tessdata_best
2. Place it in your local tessdata folder:

```
handwritten/
  tessdata/
    tel.traineddata
```

3. Set the language to Telugu before running:

```bash
# Windows (PowerShell)
$env:OCR_LANG = "tel"
$env:TESSDATA_DIR = "F:\handwritten\tessdata"
```

## Notes

- The `/upload` endpoint accepts `jpg` and `png` files.
- OCR quality depends on image clarity and lighting.
- Create an account to store OCR history and download TXT/PDF exports.
