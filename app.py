
import uuid
import logging
import json
from pathlib import Path

import cv2
import numpy as np

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    url_for
)

from werkzeug.utils import secure_filename
from ultralytics import YOLO


# =========================================================
# 1. FLASK APPLICATION
# =========================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# =========================================================
# 2. PROJECT DIRECTORIES
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "car_damage_model.pt"

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

RESULT_FOLDER = BASE_DIR / "static" / "results"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp"
}


# =========================================================
# 3. LOAD YOLO MODEL
# =========================================================

model = None

try:

    if MODEL_PATH.exists():

        model = YOLO(str(MODEL_PATH))

        logging.info("YOLO model loaded successfully.")

    else:

        logging.error(
            "YOLO model not found: %s",
            MODEL_PATH
        )

except Exception:

    logging.exception("Failed to load YOLO model.")


# =========================================================
# 4. IMPORT RAG CHATBOT
# =========================================================

CHATBOT_AVAILABLE = False

chatbot_response = None

try:

    from rag.chatbot import chatbot_response

    CHATBOT_AVAILABLE = True

    logging.info("RAG chatbot imported successfully.")

except ImportError:

    logging.warning(
        "Could not import rag.chatbot. Trying rag.chtbot..."
    )

    try:

        from rag.chtbot import chatbot_response

        CHATBOT_AVAILABLE = True

        logging.info(
            "RAG chatbot imported from rag.chtbot."
        )

    except Exception:

        logging.exception(
            "Could not import the RAG chatbot."
        )

        CHATBOT_AVAILABLE = False

        chatbot_response = None

except Exception:

    logging.exception(
        "Error initializing RAG chatbot."
    )

    CHATBOT_AVAILABLE = False

    chatbot_response = None


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def allowed_file(filename):

    if not filename or "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    return extension in ALLOWED_EXTENSIONS


def safe_chat_history(history):

    if not isinstance(history, list):
        return []

    cleaned = []

    for message in history[-10:]:

        if not isinstance(message, dict):
            continue

        role = message.get("role")

        content = message.get("content")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        cleaned.append({
            "role": role,
            "content": content[:5000]
        })

    return cleaned


def save_uploaded_image(image_file):

    if not image_file or not image_file.filename:
        raise ValueError("Please upload an image.")

    if not allowed_file(image_file.filename):

        raise ValueError(
            "Only JPG, JPEG, PNG and WEBP images are allowed."
        )

    original_name = secure_filename(
        image_file.filename
    )

    unique_name = (
        str(uuid.uuid4())
        + "_"
        + original_name
    )

    file_path = UPLOAD_FOLDER / unique_name

    image_file.save(str(file_path))

    return file_path, unique_name


def read_uploaded_image(file_path):

    """
    Read an uploaded image using OpenCV.

    Uses imdecode instead of imread for better
    compatibility with image paths and file formats.
    """

    try:

        image_bytes = np.fromfile(
            str(file_path),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:

            raise ValueError(
                "The uploaded image is invalid or unreadable."
            )

        return image

    except ValueError:

        raise

    except Exception as error:

        logging.exception(
            "Failed to read uploaded image."
        )

        raise ValueError(
            "Unable to read the uploaded image."
        ) from error


def detect_damage(image):

    """
    Run YOLO damage detection.

    Returns:
        detections
        annotated_image
    """

    if model is None:

        raise RuntimeError(
            "YOLO model is not loaded. "
            "Check model/car_damage_model.pt."
        )

    if image is None:

        raise ValueError(
            "Invalid image supplied for detection."
        )

    # Run prediction

    results = model.predict(
        source=image,
        conf=0.25,
        iou=0.45,
        verbose=False
    )

    if not results:

        raise RuntimeError(
            "YOLO returned no prediction results."
        )

    result = results[0]

    # Generate annotated image

    annotated_image = result.plot()

    if annotated_image is None:

        raise RuntimeError(
            "Failed to generate annotated image."
        )

    detections = []

    # Extract detection information

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0].item())

            confidence = float(
                box.conf[0].item()
            ) * 100

            # Handle model names as dict or list

            if isinstance(model.names, dict):

                damage_name = model.names.get(
                    class_id,
                    f"Class {class_id}"
                )

            else:

                damage_name = model.names[class_id]

            coordinates = [
                round(float(value), 2)
                for value in box.xyxy[0].tolist()
            ]

            detections.append({

                "name": str(damage_name),

                "confidence": round(
                    confidence,
                    2
                ),

                "coordinates": coordinates

            })

    logging.info(
        "Detection completed. Found %d objects.",
        len(detections)
    )

    return detections, annotated_image


def save_result_image(annotated_image, result_path):

    """
    Save the annotated image.

    Supports common image formats.
    """

    if annotated_image is None:

        raise RuntimeError(
            "Annotated image is empty."
        )

    try:

        saved = cv2.imwrite(
            str(result_path),
            annotated_image
        )

        if not saved:

            raise RuntimeError(
                "OpenCV could not save the result image."
            )

    except Exception:

        logging.exception(
            "Failed to save detection result."
        )

        raise RuntimeError(
            "Could not save the detection result."
        )


def format_detection_context(detections):

    if not detections:

        return (
            "The uploaded vehicle image was analyzed. "
            "No damage objects were detected by the model. "
            "This does not guarantee that the vehicle is undamaged."
        )

    lines = []

    for detection in detections:

        lines.append(
            "- "
            + detection["name"]
            + " (confidence: "
            + str(detection["confidence"])
            + "%)"
        )

    return (
        "The uploaded vehicle image was analyzed using the "
        "AutoInspect AI damage detection model.\n"
        "Detected objects:\n"
        + "\n".join(lines)
        + "\nPlease explain the possible damage and recommended "
        "next steps. Mention that AI detections are not a "
        "professional inspection."
    )


def get_chatbot_answer(result):

    if isinstance(result, str):

        answer = result

        sources = []

    elif isinstance(result, dict):

        answer = result.get(
            "answer",
            "Sorry, I could not generate an answer."
        )

        sources = result.get(
            "sources",
            []
        )

    else:

        answer = (
            "Sorry, I could not generate an answer."
        )

        sources = []

    return answer, sources


# =========================================================
# 6. HOME PAGE
# =========================================================

@app.route("/")
def home():

    return render_template("index.html")


# =========================================================
# 7. DAMAGE DETECTION PAGE
# =========================================================

@app.route("/detection")
def detection():

    return render_template("detection.html")


# =========================================================
# 8. CAR DAMAGE DETECTION
# =========================================================

@app.route("/detect", methods=["GET", "POST"])
def detect_damage_route():

    if request.method == "GET":

        return render_template("detection.html")

    upload_path = None

    result_path = None

    try:

        # -------------------------------------------------
        # Get uploaded image
        # -------------------------------------------------

        image_file = request.files.get("image")

        if not image_file or image_file.filename == "":

            return render_template(
                "detection.html",
                error="Please upload an image."
            ), 400

        # -------------------------------------------------
        # Validate extension
        # -------------------------------------------------

        if not allowed_file(image_file.filename):

            return render_template(
                "detection.html",
                error=(
                    "Only JPG, JPEG, PNG and WEBP "
                    "images are allowed."
                )
            ), 400

        # -------------------------------------------------
        # Check YOLO model
        # -------------------------------------------------

        if model is None:

            return render_template(
                "detection.html",
                error=(
                    "The damage detection model is unavailable. "
                    "Please check model/car_damage_model.pt."
                )
            ), 503

        # -------------------------------------------------
        # Save original image
        # -------------------------------------------------

        upload_path, unique_name = save_uploaded_image(
            image_file
        )

        logging.info(
            "Uploaded image saved: %s",
            upload_path
        )

        # -------------------------------------------------
        # Read image
        # -------------------------------------------------

        image = read_uploaded_image(
            upload_path
        )

        logging.info(
            "Image loaded successfully. Dimensions: %s",
            image.shape
        )

        # -------------------------------------------------
        # Run YOLO detection
        # -------------------------------------------------

        detections, annotated_image = detect_damage(
            image
        )

        # -------------------------------------------------
        # Save annotated image
        # -------------------------------------------------

        result_filename = (
            "result_" + unique_name
        )

        result_path = (
            RESULT_FOLDER / result_filename
        )

        save_result_image(
            annotated_image,
            result_path
        )

        logging.info(
            "Result image saved: %s",
            result_path
        )

        # -------------------------------------------------
        # Render results
        # -------------------------------------------------

        return render_template(

            "detection.html",

            image_uploaded=True,

            original_image=url_for(
                "static",
                filename="uploads/" + unique_name
            ),

            result_image=url_for(
                "static",
                filename="results/" + result_filename
            ),

            detections=detections,

            total_detections=len(detections)

        )

    except ValueError as error:

        logging.warning(
            "Image validation error: %s",
            error
        )

        return render_template(
            "detection.html",
            error=str(error)
        ), 400

    except Exception as error:

        # Full traceback will appear in terminal

        logging.exception(
            "Damage detection failed: %s",
            error
        )

        return render_template(
            "detection.html",
            error=(
                "Damage detection failed. "
                "Please check the server terminal "
                "for the detailed error."
            )
        ), 500


# =========================================================
# 9. AI ASSISTANT PAGE
# =========================================================

@app.route("/assistant")
def assistant():

    return render_template("assistant.html")


# =========================================================
# 10. RAG CHATBOT API
# =========================================================

@app.route("/chat", methods=["POST"])
def chat():

    if not CHATBOT_AVAILABLE or chatbot_response is None:

        return jsonify({

            "success": False,

            "error": (
                "The RAG chatbot is unavailable. "
                "Check the server terminal."
            )

        }), 503

    try:

        # -------------------------------------------------
        # JSON request
        # -------------------------------------------------

        if request.is_json:

            data = request.get_json(
                silent=True
            ) or {}

            question = data.get(
                "question",
                data.get("message", "")
            )

            history = data.get(
                "history",
                []
            )

            image_file = None

        # -------------------------------------------------
        # Multipart request
        # -------------------------------------------------

        else:

            question = request.form.get(
                "question",
                request.form.get("message", "")
            )

            history_string = request.form.get(
                "history",
                "[]"
            )

            try:

                history = json.loads(
                    history_string
                )

            except Exception:

                history = []

            image_file = request.files.get("image")

        # -------------------------------------------------
        # Validate question
        # -------------------------------------------------

        if not isinstance(question, str):

            return jsonify({

                "success": False,

                "error": "Invalid question."

            }), 400

        question = question.strip()

        has_image = (
            image_file is not None
            and bool(image_file.filename)
        )

        if not question and not has_image:

            return jsonify({

                "success": False,

                "error": "Please enter a question or upload an image."

            }), 400

        if len(question) > 2000:

            return jsonify({

                "success": False,

                "error": (
                    "Question is too long. "
                    "Maximum 2000 characters."
                )

            }), 400

        history = safe_chat_history(
            history
        )

        # -------------------------------------------------
        # Handle optional image
        # -------------------------------------------------

        image_context = ""

        image_url = None

        image_detections = []

        if has_image:

            if not allowed_file(image_file.filename):

                return jsonify({

                    "success": False,

                    "error": (
                        "Only JPG, JPEG, PNG and WEBP "
                        "images are allowed."
                    )

                }), 400

            if model is None:

                return jsonify({

                    "success": False,

                    "error": (
                        "Image analysis is unavailable because "
                        "the YOLO model is not loaded."
                    )

                }), 503

            # Save uploaded image

            upload_path, unique_name = save_uploaded_image(
                image_file
            )

            # Read image

            image = read_uploaded_image(
                upload_path
            )

            # Run detection

            image_detections, annotated_image = detect_damage(
                image
            )

            # Save result image

            result_filename = (
                "result_" + unique_name
            )

            result_path = (
                RESULT_FOLDER / result_filename
            )

            save_result_image(
                annotated_image,
                result_path
            )

            # Result image URL

            image_url = url_for(
                "static",
                filename="results/" + result_filename
            )

            # Build chatbot context

            image_context = format_detection_context(
                image_detections
            )

        # -------------------------------------------------
        # Combine question and image context
        # -------------------------------------------------

        if image_context:

            if question:

                final_question = (
                    question
                    + "\n\n"
                    + image_context
                )

            else:

                final_question = image_context

        else:

            final_question = question

        # -------------------------------------------------
        # Generate chatbot response
        # -------------------------------------------------

        result = chatbot_response(
            final_question,
            history
        )

        answer, sources = get_chatbot_answer(
            result
        )

        # -------------------------------------------------
        # Return JSON
        # -------------------------------------------------

        return jsonify({

            "success": True,

            "answer": answer,

            "sources": sources,

            "standalone_question": question,

            "image_uploaded": has_image,

            "image_url": image_url,

            "detections": image_detections

        })

    except ValueError as error:

        logging.warning(
            "Chat validation error: %s",
            error
        )

        return jsonify({

            "success": False,

            "error": str(error)

        }), 400

    except Exception as error:

        logging.exception(
            "RAG chatbot request failed: %s",
            error
        )

        return jsonify({

            "success": False,

            "error": (
                "Unable to generate a response. "
                "Please check the server terminal."
            )

        }), 500


# =========================================================
# 11. HEALTH CHECK
# =========================================================

@app.route("/health")
def health():

    return jsonify({

        "status": "running",

        "yolo_model": model is not None,

        "rag_chatbot": CHATBOT_AVAILABLE

    })


# =========================================================
# 12. FILE SIZE ERROR
# =========================================================

@app.errorhandler(413)
def file_too_large(error):

    if request.path == "/detect":

        return render_template(
            "detection.html",
            error="Image size exceeds the 10 MB limit."
        ), 413

    if request.path == "/chat":

        return jsonify({

            "success": False,

            "error": (
                "Image size exceeds the 10 MB limit."
            )

        }), 413

    return "File too large.", 413


# =========================================================
# 13. GENERAL ERROR HANDLER
# =========================================================

@app.errorhandler(404)
def page_not_found(error):

    if request.path.startswith("/api/"):

        return jsonify({

            "success": False,

            "error": "API endpoint not found."

        }), 404

    return "Page not found.", 404


# =========================================================
# 14. RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )
