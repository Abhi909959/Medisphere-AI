
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_DIR = BASE_DIR / "dataset" / "alzheimer_train"
TEST_DIR = BASE_DIR / "dataset" / "alzheimer_test"

MODEL_DIR = BASE_DIR / "models" / "alzheimer"
RESULT_DIR = BASE_DIR / "results" / "alzheimer"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "alzheimer_model.keras"

IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42

CLASSES = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

print("TensorFlow:", tf.__version__)
print("Starting Alzheimer's MRI training...")

# ==========================================
# 2. COLLECT AND VALIDATE DATASET
# ==========================================

train_paths = []
train_labels = []
val_paths = []
val_labels = []
test_paths = []
test_labels = []

for label, class_name in enumerate(CLASSES):

    train_class_dir = TRAIN_DIR / class_name
    test_class_dir = TEST_DIR / class_name

    if not train_class_dir.exists() or not test_class_dir.exists():
        raise FileNotFoundError(f"Missing class folder: {class_name}")

    images = sorted(train_class_dir.glob("*.jpg"))
    test_images = sorted(test_class_dir.glob("*.jpg"))

    if len(images) < 2 or len(test_images) == 0:
        raise ValueError(f"Insufficient images: {class_name}")

    # Stratified validation split within each class
    class_train, class_val = train_test_split(
        images,
        test_size=0.20,
        random_state=SEED
    )

    train_paths.extend([str(p) for p in class_train])
    train_labels.extend([label] * len(class_train))

    val_paths.extend([str(p) for p in class_val])
    val_labels.extend([label] * len(class_val))

    test_paths.extend([str(p) for p in test_images])
    test_labels.extend([label] * len(test_images))

print("\nDataset distribution:")

for i, name in enumerate(CLASSES):
    print(
        f"{name}: "
        f"Train={train_labels.count(i)}, "
        f"Validation={val_labels.count(i)}, "
        f"Test={test_labels.count(i)}"
    )

print("\nTotal training:", len(train_paths))
print("Total validation:", len(val_paths))
print("Total testing:", len(test_paths))

# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    return image, label


def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            len(paths),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = create_dataset(
    train_paths,
    train_labels,
    training=True
)

val_ds = create_dataset(
    val_paths,
    val_labels
)

test_ds = create_dataset(
    test_paths,
    test_labels
)

# ==========================================
# 4. CLASS WEIGHTS
# ==========================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASSES)),
    y=np.array(train_labels)
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(class_weights)
}

print("\nClass weights:", class_weights)

# ==========================================
# 5. DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.10),
], name="data_augmentation")

# ==========================================
# 6. MOBILENETV2 MODEL
# ==========================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers initially
base_model.trainable = False

inputs = tf.keras.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3)
)

x = augmentation(inputs)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.35)(x)

x = tf.keras.layers.Dense(
    128,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.25)(x)

outputs = tf.keras.layers.Dense(
    len(CLASSES),
    activation="softmax"
)(x)

model = tf.keras.Model(
    inputs,
    outputs
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 7. TRAINING CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]

# ==========================================
# 8. START TRAINING
# ==========================================

print("\nTraining started...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

print("\nTraining completed!")

# ==========================================
# 9. LOAD BEST MODEL
# ==========================================

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

# ==========================================
# 10. TEST EVALUATION
# ==========================================

test_loss, test_accuracy = best_model.evaluate(
    test_ds,
    verbose=1
)

print("\n========== TEST RESULTS ==========")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

predictions = best_model.predict(
    test_ds,
    verbose=1
)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

true_labels = np.array(test_labels)

report = classification_report(
    true_labels,
    predicted_labels,
    labels=np.arange(len(CLASSES)),
    target_names=CLASSES,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

with open(
    RESULT_DIR / "classification_report.txt",
    "w"
) as file:
    file.write(report)

# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=np.arange(len(CLASSES))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

fig, ax = plt.subplots(figsize=(10, 8))

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Alzheimer's MRI Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png"
)

plt.close()

# ==========================================
# 13. TRAINING ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Alzheimer's Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.savefig(
    RESULT_DIR / "accuracy_graph.png"
)

plt.close()

# ==========================================
# 14. TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Alzheimer's Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    RESULT_DIR / "loss_graph.png"
)

plt.close()

# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Model saved:", MODEL_PATH)
print("Report saved:", RESULT_DIR / "classification_report.txt")
print("Confusion matrix:", RESULT_DIR / "confusion_matrix.png")
print("Accuracy graph:", RESULT_DIR / "accuracy_graph.png")
print("Loss graph:", RESULT_DIR / "loss_graph.png")

print("\nAlzheimer's model training pipeline completed!")
