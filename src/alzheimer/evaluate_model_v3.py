
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

TEST_DIR = BASE_DIR / "dataset" / "alzheimer_test"
MODEL_PATH = BASE_DIR / "models" / "alzheimer" / "alzheimer_model_v3.keras"

RESULT_DIR = BASE_DIR / "results" / "alzheimer_v3"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

IMG_SIZE = 160
BATCH_SIZE = 32

# ==========================================
# 2. CHECK MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model missing: {MODEL_PATH}")

print("Loading Alzheimer V3 model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")

# ==========================================
# 3. LOAD TEST IMAGES
# ==========================================

test_paths = []
test_labels = []

for label, class_name in enumerate(CLASSES):

    folder = TEST_DIR / class_name
    images = sorted(folder.glob("*.jpg"))

    if len(images) == 0:
        raise ValueError(f"No test images found: {folder}")

    test_paths.extend([str(p) for p in images])
    test_labels.extend([label] * len(images))

print("\nTotal test images:", len(test_paths))

# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def load_image(path, label):

    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    return image, label


test_ds = tf.data.Dataset.from_tensor_slices(
    (test_paths, test_labels)
)

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# ==========================================
# 5. FINAL TEST EVALUATION
# ==========================================

test_loss, test_accuracy = model.evaluate(
    test_ds,
    verbose=1
)

print("\n========== V3 FINAL TEST RESULTS ==========")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

predictions = model.predict(test_ds, verbose=1)

predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.array(test_labels)

report = classification_report(
    true_labels,
    predicted_labels,
    labels=np.arange(len(CLASSES)),
    target_names=CLASSES,
    zero_division=0
)

print("\n========== V3 TEST CLASSIFICATION REPORT ==========")
print(report)

with open(
    RESULT_DIR / "test_classification_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=np.arange(len(CLASSES))
)

print("\n========== V3 TEST CONFUSION MATRIX ==========")
print("Rows = Actual classes")
print("Columns = Predicted classes")

print("\nClass order:")

for i, class_name in enumerate(CLASSES):
    print(f"{i}: {class_name}")

print("\nConfusion Matrix:")
print(cm)

# Save confusion matrix as TXT
with open(
    RESULT_DIR / "test_confusion_matrix.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("Rows = Actual classes\n")
    f.write("Columns = Predicted classes\n\n")

    for i, class_name in enumerate(CLASSES):
        f.write(f"{i}: {class_name}\n")

    f.write("\nConfusion Matrix:\n")
    f.write(np.array2string(cm))

# Save confusion matrix as PNG
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

fig, ax = plt.subplots(figsize=(10, 8))

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)

ax.set_title("Alzheimer V3 Final Test Confusion Matrix")
fig.tight_layout()

png_path = RESULT_DIR / "test_confusion_matrix.png"

try:
    fig.savefig(
        str(png_path),
        dpi=200,
        bbox_inches="tight",
        format="png"
    )
    print("\nConfusion matrix PNG saved:", png_path)

except OSError as error:
    print("\nPNG save failed:", error)
    print("Confusion matrix TXT is available instead.")

finally:
    plt.close(fig)

# ==========================================
# 8. SAVE FINAL SUMMARY
# ==========================================

summary = (
    f"V3 Test Loss: {test_loss:.4f}\n"
    f"V3 Test Accuracy: {test_accuracy * 100:.2f}%\n"
    f"Total Test Images: {len(test_paths)}\n"
)

with open(
    RESULT_DIR / "test_summary.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(summary)

print("\n========== FINAL SUMMARY ==========")
print(summary)

print("Final test evaluation completed.")
print("Results saved in:", RESULT_DIR)
