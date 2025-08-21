import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# Load trained model
MODEL_PATH = "models/model.h5"
model = load_model(MODEL_PATH)

# Hard-coded class labels (must match your training folder classes order!)
CLASS_NAMES = [
    "BA-cellulitis",
    "BA-impetigo",
    "FU-athlete-foot",
    "FU-nail-fungus",
    "FU-ringworm",
    "PA-cutaneous-larva-migrans",
    "VI-chickenpox",
    "VI-shingles"
]

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def prepare_image(img_path, target_size=(128, 128)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return "No file uploaded", 400

        file = request.files["file"]
        if file.filename == "":
            return "No selected file", 400

        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # Preprocess and predict
            img_array = prepare_image(filepath)
            preds = model.predict(img_array)
            pred_idx = np.argmax(preds, axis=1)[0]
            pred_label = CLASS_NAMES[pred_idx]
            pred_conf = float(np.max(preds)) * 100

            # Format class probabilities
            probs = {CLASS_NAMES[i]: float(preds[0][i] * 100) for i in range(len(CLASS_NAMES))}

            return render_template("result.html",
                                   filename=file.filename,
                                   label=pred_label,
                                   confidence=round(pred_conf, 2),
                                   probabilities=probs)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
