
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load saved model
model = tf.keras.models.load_model(
    "models/skin_cancer_model.keras",
    compile=False
)

print("MODEL LOADED SUCCESSFULLY!")

# Preprocess test images exactly once
test_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_data = test_gen.flow_from_directory(
    "dataset/test",
    target_size=(160, 160),
    batch_size=8,
    classes=["benign", "malignant"],
    class_mode="binary",
    shuffle=False
)

# Actual labels
y_true = test_data.classes

# Model predictions
predictions = model.predict(test_data, verbose=1)
y_pred = (predictions.ravel() >= 0.5).astype(int)

# Confusion Matrix
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

# Classification Report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Benign", "Malignant"],
    zero_division=0
))
import os

os.makedirs("results", exist_ok=True)

with open("results/evaluation_report.txt", "w") as file:
    file.write("MEDISPHERE AI - SKIN CANCER MODEL\n\n")

    file.write("CONFUSION MATRIX\n")
    file.write(str(confusion_matrix(y_true, y_pred, labels=[0, 1])))

    file.write("\n\nCLASSIFICATION REPORT\n")
    file.write(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        zero_division=0
    ))

print("\nEvaluation report saved in results/evaluation_report.txt")