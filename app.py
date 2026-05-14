from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model(
    "deepfake_model.h5"
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    filepath = os.path.join(
        "static",
        file.filename
    )

    file.save(filepath)

    # Read image
    img = cv2.imread(filepath)

    # Resize
    img = cv2.resize(img, (64, 64))

    # Normalize
    img = img / 255.0

    # Reshape
    img = np.reshape(img, (1, 64, 64, 3))

    # Prediction
    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        result = "Fake Face"
    else:
        result = "Real Face"

    return render_template(
        "index.html",
        result=result
    )

if __name__ == "__main__":
    app.run(debug=True)