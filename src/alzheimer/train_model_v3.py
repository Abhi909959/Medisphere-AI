
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from collections import Counter
import math

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_DIR = BASE_DIR / "dataset" / "alzheimer_train"
V2_MODEL = BASE_DIR / "models" / "alzheimer" / "alzheimer_model_v2.keras"

V3_MODEL = BASE_DIR / "models" / "alzheimer" / "alzheimer_model_v3.keras"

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
EPOCHS = 20
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# ==========================================
# 2. CHECK FILES
# ==========================================

if not V2_MODEL.exists():
    raise FileNotFoundError(f"V2 model missing: {V2_MODEL}")

print("Loading trained V2 model...")

model = tf.keras.models.load_model(V2_MODEL)

print("V2 model loaded successfully.")

# ==========================================
# 3. TRAIN / VALIDATION SPLIT
# ==========================================

train_paths = []
train_labels = []
val_paths = []
val_labels = []

class_train_paths = []

for label, class_name in enumerate(CLASSES):

    folder = TRAIN_DIR / class_name
    images = sorted(folder.glob("*.jpg"))

    if len(images) < 2:
        raise ValueError(f"Insufficient images: {class_name}")

    class_train, class_val = train_test_split(
        images,
        test_size=0.20,
        random_state=SEED
    )

    class_train_paths.append([str(p) for p in class_train])

    train_paths.extend([str(p) for p in class_train])
    train_labels.extend([label] * len(class_train))

    val_paths.extend([str(p) for p in class_val])
    val_labels.extend([label] * len(class_val))

print("\nOriginal training distribution:")
print(Counter(train_labels))

print("\nTraining images:", len(train_paths))
print("Validation images:", len(val_paths))

# ==========================================
# 4. LIGHT DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.03),
    tf.keras.layers.RandomZoom(0.08)
], name="v3_augmentation")

def load_image(path, label, training=False):

    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])

    if training:
        image = augmentation(image, training=True)

    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)

    return image, label


# ==========================================
# 5. BALANCED SAMPLING
# ==========================================

class_datasets = []

for label, paths in enumerate(class_train_paths):

    labels = [label] * len(paths)

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    ds = ds.shuffle(
        buffer_size=len(paths),
        seed=SEED
    ).repeat()

    ds = ds.map(
        lambda path, y: load_image(path, y, True),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    class_datasets.append(ds)

# Equal sampling probability for all four classes
train_ds = tf.data.Dataset.sample_from_datasets(
    class_datasets,
    weights=[0.25, 0.25, 0.25, 0.25],
    seed=SEED
)

steps_per_epoch = math.ceil(len(train_paths) / BATCH_SIZE)

train_ds = train_ds.batch(BATCH_SIZE)
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

# ==========================================
# 6. VALIDATION DATASET
# ==========================================

def make_validation_dataset(paths, labels):

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    ds = ds.map(
        lambda path, y: load_image(path, y, False),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds

val_ds = make_validation_dataset(val_paths, val_labels)

# ==========================================
# 7. FIND MOBILENETV2
# ==========================================

base_model = None

for layer in model.layers:

    if (
        isinstance(layer, tf.keras.Model)
        and "mobilenetv2" in layer.name.lower()
    ):
        base_model = layer
        break

if base_model is None:
    raise RuntimeError("MobileNetV2 base model not found.")

# ==========================================
# 8. FINE-TUNING
# ==========================================

print("\nPreparing V3 fine-tuning...")

base_model.trainable = True

for layer in base_model.layers:
    layer.trainable = False

for layer in base_model.layers[-30:]:

    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

print(
    "Trainable layers:",
    sum(int(layer.trainable) for layer in base_model.layers)
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=5e-6
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ==========================================
# 9. CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(V3_MODEL),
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
# 10. TRAIN V3
# ==========================================

print("\nStarting Alzheimer V3 training...")
print("Balanced sampling enabled.")
print("Class weights disabled intentionally.")
print("Test dataset will NOT be used during training.")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    callbacks=callbacks
)

print("\nV3 training completed.")

# ==========================================
# 11. LOAD BEST V3 MODEL
# ==========================================

best_model = tf.keras.models.load_model(V3_MODEL)

# ==========================================
# 12. VALIDATION EVALUATION ONLY
# ==========================================

val_loss, val_accuracy = best_model.evaluate(
    val_ds,
    verbose=1
)

print("\nV3 VALIDATION ACCURACY:", round(val_accuracy * 100, 2), "%")

predictions = best_model.predict(val_ds, verbose=1)

predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.array(val_labels)

report = classification_report(
    true_labels,
    predicted_labels,
    labels=np.arange(len(CLASSES)),
    target_names=CLASSES,
    zero_division=0
)

print("\nV3 VALIDATION REPORT")
print(report)

with open(RESULT_DIR / "classification_report.txt", "w") as f:
    f.write(report)

# ==========================================
# 13. CONFUSION MATRIX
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
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)

plt.title("Alzheimer's V3 Validation Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULT_DIR / "confusion_matrix.png")
plt.close()

# ==========================================
# 14. TRAINING GRAPHS
# ==========================================

plt.figure(figsize=(9, 5))
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("V3 Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(RESULT_DIR / "accuracy_graph.png")
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("V3 Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig(RESULT_DIR / "loss_graph.png")
plt.close()

# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n========== V3 FINAL SUMMARY ==========")
print("Starting model:", V2_MODEL)
print("V3 model:", V3_MODEL)
print("Validation accuracy:", round(val_accuracy * 100, 2), "%")
print("Results folder:", RESULT_DIR)

print("\nV3 pipeline completed successfully!")
