
import tensorflow as tf
import numpy as np
import sys
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load trained model
model = tf.keras.models.load_model(
    "models/skin_cancer_model.keras",
    compile=False
)

def predict_skin_cancer(image_path):

    # Load image
    img = image.load_img(
        image_path,
        target_size=(160, 160)
    )

    # Convert image to array
    img_array = image.img_to_array(img)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Preprocess image
    img_array = preprocess_input(img_array)

    # Predict
    prediction = model.predict(img_array, verbose=0)[0][0]

    # Display result
    print("\n===== MediSphere AI =====")

    if prediction >= 0.5:
        print("Prediction: Malignant")
        confidence = prediction * 100
    else:
        print("Prediction: Benign")
        confidence = (1 - prediction) * 100

    print(f"Model score: {confidence:.2f}%")
    print("=========================")
    print("Research prototype only - Not a medical diagnosis.")

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python src\\predict.py <image_path>")
    else:
        predict_skin_cancer(sys.argv[1])
