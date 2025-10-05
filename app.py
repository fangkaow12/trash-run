import base64
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
from io import BytesIO
from PIL import Image
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)  # สำหรับทดสอบ เปิด CORS ทุกที่

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.h5")
model = load_model(MODEL_PATH)

def preprocess(img, target_size=(28, 28)):
    img = img.convert("L")
    img = img.resize(target_size)
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, target_size[1], target_size[0], 1)
    return img_array

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "API is running"}), 200

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or "image_base64" not in data:
        return jsonify({"error": "No image provided"}), 400

    try:
        image_data = data["image_base64"]
        if "," in image_data:
            image_data = image_data.split(",")[1]
        img = Image.open(BytesIO(base64.b64decode(image_data)))

        input_data = preprocess(img)
        prediction = model.predict(input_data)
        predicted_class = int(np.argmax(prediction, axis=1)[0])

        return jsonify({
            "prediction": prediction.tolist(),
            "predicted_class": predicted_class
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

