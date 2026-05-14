import tensorflow as tf
import numpy as np
import cv2

# Load trained model
model = tf.keras.models.load_model(
    "deepfake_model.h5"
)

# Load image
img = cv2.imread("test.jpg")

# Resize image
img = cv2.resize(img, (64, 64))

# Normalize image
img = img / 255.0

# Reshape image
img = np.reshape(img, (1, 64, 64, 3))

# Predict
prediction = model.predict(img)

print(prediction)

# Result
if prediction[0][0] > 0.5:
    print("Fake Face")
else:
    print("Real Face")