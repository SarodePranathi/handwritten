import os
import re
import shutil
import sqlite3
from datetime import datetime
from functools import wraps
from io import BytesIO
from typing import Tuple

from flask import Flask, jsonify, redirect, render_template, request, send_file, session, url_for
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from fpdf import FPDF
from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash, generate_password_hash
import pytesseract
import threading

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, "uploads")
DATABASE_PATH = os.path.join(APP_ROOT, "app.db")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
OCR_LANG = os.getenv("OCR_LANG", "eng")
TESSDATA_DIR = os.getenv("TESSDATA_DIR")
OCR_PSM = os.getenv("OCR_PSM", "3")
OCR_THRESHOLD = int(os.getenv("OCR_THRESHOLD", "180"))
OCR_BINARIZE = os.getenv("OCR_BINARIZE", "0") == "1"
OCR_PSMS = os.getenv("OCR_PSMS", "6,7,11,3")
OCR_HASH_SIZE = int(os.getenv("OCR_HASH_SIZE", "8"))
OCR_HASH_THRESHOLD = int(os.getenv("OCR_HASH_THRESHOLD", "10"))
OCR_BACKEND = os.getenv("OCR_BACKEND", "auto").lower()
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()
HTR_MODEL_DIR = os.getenv("HTR_MODEL_DIR", os.path.join(APP_ROOT, "htr_model"))
HTR_PREDICTOR = None
ACTIVE_LEARNING_ENABLED = os.getenv("ACTIVE_LEARNING_ENABLED", "1") == "1"
RETRAINING_LOCK = threading.Lock()
LAST_RETRAIN_TIME = None

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret-key")


def get_htr_predictor():
    global HTR_PREDICTOR
    if HTR_PREDICTOR is None:
        from htr.predict import HTRPredictor

        HTR_PREDICTOR = HTRPredictor(HTR_MODEL_DIR)
    return HTR_PREDICTOR


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                history_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                original_text TEXT NOT NULL,
                corrected_text TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (history_id) REFERENCES history(id),
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS image_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_hash TEXT NOT NULL,
                hash_bits INTEGER NOT NULL,
                corrected_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return func(*args, **kwargs)

    return wrapper


def current_user_email() -> str | None:
    user_id = session.get("user_id")
    if not user_id:
        return None

    with get_db() as conn:
        row = conn.execute("SELECT email FROM users WHERE id = ?", (user_id,)).fetchone()
        return row["email"] if row else None


def apply_correction_memory(user_id: int, text: str) -> str:
    if not text.strip():
        return text

    with get_db() as conn:
        row = conn.execute(
            """
            SELECT corrected_text
            FROM corrections
            WHERE user_id = ? AND original_text = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id, text),
        ).fetchone()

    if not row:
        return text

    return row["corrected_text"]


def compute_ahash(image: Image.Image, hash_size: int) -> int:
    resized = ImageOps.grayscale(image).resize((hash_size, hash_size))
    pixels = list(resized.getdata())
    avg = sum(pixels) / len(pixels)
    bits = 0
    for idx, pixel in enumerate(pixels):
        if pixel >= avg:
            bits |= 1 << idx
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def find_similar_image_correction(image: Image.Image, strict: bool = False) -> Tuple[str | None, int | None]:
    """
    Find corrected text for similar images using perceptual hashing.
    Returns: (corrected_text, hamming_distance) or (None, None) if no match
    """
    hash_size = max(4, OCR_HASH_SIZE)
    hash_bits = hash_size * hash_size
    current_hash = compute_ahash(image, hash_size)

    with get_db() as conn:
        rows = conn.execute(
            "SELECT image_hash, hash_bits, corrected_text, created_at FROM image_memory ORDER BY created_at DESC"
        ).fetchall()

    best_text = None
    best_distance = None
    threshold = 5 if strict else OCR_HASH_THRESHOLD  # Stricter matching for exact duplicates
    
    for row in rows:
        if row["hash_bits"] != hash_bits:
            continue
        
        try:
            stored_hash = int(row["image_hash"], 16)
        except (ValueError, TypeError):
            continue
            
        distance = hamming_distance(current_hash, stored_hash)
        
        # Keep track of best match
        if distance <= threshold and (best_distance is None or distance < best_distance):
            best_distance = distance
            best_text = row["corrected_text"]

    return best_text, best_distance


def score_ocr_text(text: str) -> int:
    """Heuristic score used to compare OCR outputs from different backends."""
    cleaned = clean_recognized_text(text)
    if not cleaned:
        return 0

    total = len(cleaned)
    alnum = sum(ch.isalnum() for ch in cleaned)
    spaces = sum(ch.isspace() for ch in cleaned)
    punctuation = sum(ch in ".,!?:;'\"-()" for ch in cleaned)
    noisy_symbols = sum(not ch.isalnum() and not ch.isspace() and ch not in ".,!?:;'\"-()/" for ch in cleaned)
    words = len(cleaned.split())

    # Favor readable text with letters/digits and multiple words; penalize noisy symbols.
    readability_bonus = int((alnum / max(total, 1)) * 20)
    penalty = noisy_symbols * 3
    return alnum + min(spaces, 10) + min(punctuation, 8) + (words * 3) + readability_bonus - penalty


def clean_recognized_text(text: str) -> str:
    """Normalize OCR output while preserving natural word/line boundaries."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "".join(ch for ch in cleaned if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"([.!?,-])\1{2,}", r"\1", cleaned)
    return cleaned.strip()


def is_likely_nonsense(text: str) -> bool:
    """Detect obviously low-quality OCR/HTR output (repetitions, symbol soup)."""
    cleaned = clean_recognized_text(text)
    if not cleaned:
        return True

    if len(cleaned) < 3:
        return True

    letters = [ch.lower() for ch in cleaned if ch.isalpha()]
    if letters:
        unique_ratio = len(set(letters)) / len(letters)
        if unique_ratio < 0.15 and len(letters) >= 12:
            return True

    # Detect repetitive bigram patterns like 'dgdgdg' or 'ororor'.
    compact = "".join(ch.lower() for ch in cleaned if ch.isalnum())
    if len(compact) >= 10:
        bigrams = [compact[i : i + 2] for i in range(len(compact) - 1)]
        if bigrams:
            most_common = max(bigrams.count(bg) for bg in set(bigrams))
            if most_common / len(bigrams) > 0.4:
                return True

    # Penalize strings with almost no spaces despite large character count.
    if len(cleaned) >= 25 and cleaned.count(" ") == 0:
        return True

    return False


def _otsu_threshold(gray: Image.Image) -> Image.Image:
    """Compute Otsu binarization for handwriting contrast improvement."""
    array = np.array(gray)
    hist, _ = np.histogram(array, bins=256, range=(0, 256))
    total = array.size
    sum_total = np.dot(np.arange(256), hist)

    sum_bg = 0.0
    weight_bg = 0
    max_var = -1.0
    threshold = 127

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

        if between > max_var:
            max_var = between
            threshold = t

    return gray.point(lambda p: 255 if p > threshold else 0)


def _build_tesseract_variants(image: Image.Image) -> list[Image.Image]:
    """Generate multiple preprocessed views and let OCR scoring pick the best."""
    gray = ImageOps.grayscale(image)
    gray = ImageOps.autocontrast(gray)

    base = gray.filter(ImageFilter.MedianFilter(size=3))
    sharp = base.filter(ImageFilter.UnsharpMask(radius=2, percent=180, threshold=3))
    otsu = _otsu_threshold(base)
    inverted_otsu = ImageOps.invert(otsu)

    variants = [base, sharp, otsu, inverted_otsu]
    upscaled = []
    for variant in variants:
        width, height = variant.size
        scale = 3 if max(width, height) < 1200 else 2
        upscaled.append(variant.resize((width * scale, height * scale), Image.Resampling.LANCZOS))

    return upscaled


def _resolve_psm_order(image: Image.Image) -> list[str]:
    """Prefer line-oriented PSMs for short/wide images; otherwise keep configured order."""
    configured = [p.strip() for p in OCR_PSMS.split(",") if p.strip().isdigit()]
    if not configured:
        configured = [OCR_PSM]

    width, height = image.size
    is_likely_single_line = width >= (height * 4)

    preferred = ["7", "13", "6", "11", "3"] if is_likely_single_line else ["6", "3", "11", "7"]
    merged = []
    for psm in preferred + configured:
        if psm not in merged:
            merged.append(psm)
    return merged


def select_best_prediction(htr_text: str, tess_text: str, preferred_backend: str) -> Tuple[str, str]:
    """Pick the best text between HTR and Tesseract with optional backend tie-break preference."""
    htr_clean = clean_recognized_text(htr_text)
    tess_clean = clean_recognized_text(tess_text)

    htr_score = score_ocr_text(htr_clean)
    tess_score = score_ocr_text(tess_clean)

    # Force fallback if HTR output appears nonsensical and OCR has usable text.
    if is_likely_nonsense(htr_clean):
        htr_score -= 100
    if is_likely_nonsense(tess_clean):
        tess_score -= 40

    if htr_score > tess_score:
        return htr_clean, "htr"
    if tess_score > htr_score:
        return tess_clean, "tesseract"

    # Tie-break: respect configured backend when both look equally strong.
    if preferred_backend == "htr" and htr_clean:
        return htr_clean, "htr"
    if preferred_backend == "tesseract" and tess_clean:
        return tess_clean, "tesseract"

    # Final tie-break in auto mode: prefer longer non-empty output.
    if len(htr_clean) >= len(tess_clean):
        return htr_clean, "htr" if htr_clean else "none"
    return tess_clean, "tesseract" if tess_clean else "none"


def run_htr_ocr(image: Image.Image) -> Tuple[str, str | None]:
    try:
        predictor = get_htr_predictor()
        if hasattr(predictor, "predict_with_score"):
            text, confidence = predictor.predict_with_score(image)
            text = clean_recognized_text(text)
            if text:
                print(f"[HTR] Model prediction (score={confidence:.3f}): {text}")
            return text, None

        text = clean_recognized_text(predictor.predict(image) or "")
        if text:
            print(f"[HTR] Model prediction: {text}")
        return text, None
    except Exception as e:
        error_message = str(e)
        print(f"[!] HTR prediction error: {error_message}")
        return "", error_message


def run_tesseract_ocr(image: Image.Image) -> Tuple[str, str | None]:
    try:
        resolved_tesseract = TESSERACT_CMD or shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        pytesseract.pytesseract.tesseract_cmd = resolved_tesseract

        variants = _build_tesseract_variants(image)

        # Use LSTM-only OCR engine and allow language override via env.
        ocr_base = f"--oem 1 -l {OCR_LANG}"
        if TESSDATA_DIR:
            ocr_base += f" --tessdata-dir {TESSDATA_DIR}"

        # Try multiple PSM modes and pick the most complete result.
        psms = _resolve_psm_order(image)

        best_text = ""
        best_score = -1
        first_error = None
        for variant in variants:
            processed = variant
            if OCR_BINARIZE:
                processed = processed.point(lambda p: 255 if p > OCR_THRESHOLD else 0)

            for psm in psms:
                ocr_config = f"{ocr_base} --psm {psm} -c preserve_interword_spaces=1"
                try:
                    candidate = clean_recognized_text(pytesseract.image_to_string(processed, config=ocr_config))
                    score = score_ocr_text(candidate)
                    if score > best_score:
                        best_text = candidate
                        best_score = score
                except Exception as e:
                    if first_error is None:
                        first_error = str(e)

        if best_text:
            print(f"[Tesseract] OCR result: {best_text}")
            return best_text, None

        if first_error:
            print(f"[!] Tesseract OCR attempts failed: {first_error}")
            return "", first_error

        return "", None
    except Exception as e:
        error_message = str(e)
        print(f"[!] Tesseract error: {error_message}")
        return "", error_message


@app.route("/")
@login_required
def index():
    user_id = session["user_id"]
    with get_db() as conn:
        items = conn.execute(
            "SELECT id, filename, text, created_at FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 8",
            (user_id,),
        ).fetchall()
    return render_template("index.html", history=items, user_email=current_user_email())


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not email or not password:
            return render_template("register.html", error="Email and password are required.")

        password_hash = generate_password_hash(password)
        try:
            with get_db() as conn:
                conn.execute(
                    "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                    (email, password_hash, datetime.utcnow().isoformat()),
                )
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            return render_template("register.html", error="Email already registered.")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        with get_db() as conn:
            user = conn.execute(
                "SELECT id, password_hash FROM users WHERE email = ?",
                (email,),
            ).fetchone()

        if not user or not check_password_hash(user["password_hash"], password):
            return render_template("login.html", error="Invalid email or password.")

        session["user_id"] = user["id"]
        return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


def is_allowed_file(filename: str) -> bool:
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXTENSIONS


def retrain_model_async():
    """Background task: Retrain the model on accumulated corrections."""
    global LAST_RETRAIN_TIME
    
    if not ACTIVE_LEARNING_ENABLED:
        return
    
    # Prevent concurrent retraining
    if not RETRAINING_LOCK.acquire(blocking=False):
        return
    
    try:
        from htr.active_learning import retrain_model_on_corrections, should_retrain
        
        if should_retrain(DATABASE_PATH, min_corrections=3):
            print("[Active Learning] Starting model retraining...")
            success = retrain_model_on_corrections(
                HTR_MODEL_DIR,
                DATABASE_PATH,
                epochs=1,
                batch_size=4,
                learning_rate=0.00001,  # Very low LR for fine-tuning
            )
            if success:
                print("[Active Learning] Model retrained successfully!")
                LAST_RETRAIN_TIME = datetime.utcnow()
                # Reload predictor to use updated weights
                global HTR_PREDICTOR
                HTR_PREDICTOR = None
            else:
                print("[Active Learning] Retraining failed")
    except Exception as e:
        print(f"[Active Learning] Error: {e}")
    finally:
        RETRAINING_LOCK.release()




@app.route("/upload", methods=["POST"])
@login_required
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No file part named 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not is_allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use jpg or png."}), 400

    filename = secure_filename(file.filename)
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    saved_name = f"{timestamp}_{filename}"
    user_id = session["user_id"]
    user_folder = os.path.join(app.config["UPLOAD_FOLDER"], str(user_id))
    save_path = os.path.join(user_folder, saved_name)

    os.makedirs(user_folder, exist_ok=True)
    file.save(save_path)

    with Image.open(save_path) as opened:
        image = opened.convert("RGB")

    # **PRIORITY 1**: Check image memory FIRST - use corrected text from previous corrections
    memory_text, memory_distance = find_similar_image_correction(image, strict=False)
    source = "memory"
    htr_text = ""
    tess_text = ""
    htr_error = None
    tess_error = None

    if memory_text:
        text = memory_text
        print(f"[Memory] Found similar image correction (distance: {memory_distance}): {text}")
    else:
        # Run both engines so the final output is based on HTR + OCR together.
        htr_text, htr_error = run_htr_ocr(image)
        tess_text, tess_error = run_tesseract_ocr(image)

        text, source = select_best_prediction(htr_text, tess_text, OCR_BACKEND)
        if not text:
            source = "none"

    created_at = datetime.utcnow().isoformat()
    with get_db() as conn:
        cursor = conn.execute(
            "INSERT INTO history (user_id, filename, text, created_at) VALUES (?, ?, ?, ?)",
            (user_id, saved_name, text, created_at),
        )

    response_payload = {
        "text": text,
        "source": source,
        "htr_text": (htr_text or "").strip(),
        "ocr_text": (tess_text or "").strip(),
        "history_id": cursor.lastrowid,
        "created_at": created_at,
    }
    if source == "none" or htr_error or tess_error:
        response_payload["error_detail"] = {
            "htr": htr_error if "htr_error" in locals() else None,
            "tesseract": tess_error if "tess_error" in locals() else None,
        }

    return jsonify(response_payload)


@app.route("/download/<int:history_id>")
@login_required
def download(history_id: int):
    user_id = session["user_id"]
    with get_db() as conn:
        item = conn.execute(
            "SELECT filename, text, created_at FROM history WHERE id = ? AND user_id = ?",
            (history_id, user_id),
        ).fetchone()

    if not item:
        return "Not found", 404

    text = item["text"]
    file_root, _ = os.path.splitext(item["filename"])
    fmt = request.args.get("format", "txt")

    if fmt == "pdf":
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Handwritten OCR Result", ln=1)
        pdf.set_font("Helvetica", "", 12)
        pdf.multi_cell(0, 6, text)
        pdf_bytes = pdf.output(dest="S")
        if isinstance(pdf_bytes, str):
            pdf_bytes = pdf_bytes.encode("latin-1")
        return send_file(
            BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"{file_root}.pdf",
        )

    return send_file(
        BytesIO(text.encode("utf-8")),
        mimetype="text/plain",
        as_attachment=True,
        download_name=f"{file_root}.txt",
    )


@app.route("/history/<int:history_id>/delete", methods=["POST"])
@login_required
def delete_history(history_id: int):
    user_id = session["user_id"]
    with get_db() as conn:
        cursor = conn.execute(
            "DELETE FROM history WHERE id = ? AND user_id = ?",
            (history_id, user_id),
        )

    if request.headers.get("X-Requested-With") != "XMLHttpRequest":
        return redirect(url_for("index"))

    if cursor.rowcount == 0:
        return jsonify({"error": "Not found"}), 404

    return jsonify({"ok": True})


@app.route("/history/clear", methods=["POST"])
@login_required
def clear_history():
    user_id = session["user_id"]
    with get_db() as conn:
        conn.execute("DELETE FROM history WHERE user_id = ?", (user_id,))

    if request.headers.get("X-Requested-With") != "XMLHttpRequest":
        return redirect(url_for("index"))

    return jsonify({"ok": True})


@app.route("/history/<int:history_id>/update", methods=["POST"])
@login_required
def update_history(history_id: int):
    user_id = session["user_id"]
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Text is required"}), 400

    with get_db() as conn:
        row = conn.execute(
            "SELECT text, filename FROM history WHERE id = ? AND user_id = ?",
            (history_id, user_id),
        ).fetchone()

        if not row:
            return jsonify({"error": "Not found"}), 404

        original_text = row["text"]
        if original_text.strip() == text:
            return jsonify({"ok": True})

        conn.execute(
            "INSERT INTO corrections (history_id, user_id, original_text, corrected_text, created_at) VALUES (?, ?, ?, ?, ?)",
            (history_id, user_id, original_text, text, datetime.utcnow().isoformat()),
        )

        image_path = os.path.join(app.config["UPLOAD_FOLDER"], str(user_id), row["filename"])
        if os.path.exists(image_path):
            try:
                image = Image.open(image_path)
                hash_size = max(4, OCR_HASH_SIZE)
                image_hash = compute_ahash(image, hash_size)
                hash_bits = hash_size * hash_size
                conn.execute(
                    "INSERT INTO image_memory (image_hash, hash_bits, corrected_text, created_at) VALUES (?, ?, ?, ?)",
                    (f"{image_hash:0{hash_bits // 4}x}", hash_bits, text, datetime.utcnow().isoformat()),
                )
            except Exception:
                pass

        cursor = conn.execute(
            "UPDATE history SET text = ? WHERE id = ? AND user_id = ?",
            (text, history_id, user_id),
        )

    if cursor.rowcount == 0:
        return jsonify({"error": "Not found"}), 404

    # **NEW**: Trigger async retraining on correction
    threading.Thread(target=retrain_model_async, daemon=True).start()

    return jsonify({"ok": True})


@app.route("/api/retrain", methods=["POST"])
@login_required
def api_retrain():
    """Manually trigger model retraining on accumulated corrections."""
    if not ACTIVE_LEARNING_ENABLED:
        return jsonify({"error": "Active learning is disabled"}), 400

    # Run retraining in background
    threading.Thread(target=retrain_model_async, daemon=True).start()
    
    return jsonify({
        "ok": True,
        "message": "Retraining started",
        "last_retrain": LAST_RETRAIN_TIME.isoformat() if LAST_RETRAIN_TIME else None
    })


@app.route("/api/model-status")
@login_required
def api_model_status():
    """Get current model and active learning status."""
    try:
        from htr.active_learning import should_retrain
        
        conn = sqlite3.connect(DATABASE_PATH)
        corrections_count = conn.execute("SELECT COUNT(*) as cnt FROM corrections").fetchone()[0]
        
        try:
            last_retrain = conn.execute(
                "SELECT timestamp, num_corrections, epochs FROM model_retraining_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
        except sqlite3.OperationalError:
            last_retrain = None
        
        conn.close()
        
        return jsonify({
            "backend": OCR_BACKEND,
            "active_learning_enabled": ACTIVE_LEARNING_ENABLED,
            "corrections_accumulated": corrections_count,
            "should_retrain": should_retrain(DATABASE_PATH, min_corrections=3),
            "last_retrain": {
                "timestamp": last_retrain[0],
                "num_corrections": last_retrain[1],
                "epochs": last_retrain[2]
            } if last_retrain else None
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
