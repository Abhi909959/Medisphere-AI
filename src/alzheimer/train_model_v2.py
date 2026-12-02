
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_DIR = BASE_DIR / "dataset" / "alzheimer_train"
TEST_DIR = BASE_DIR / "dataset" / "alzheimer_test"

V1_MODEL = BASE_DIR / "models" / "alzheimer" / "alzheimer_model_v1_backup.keras"
V2_MODEL = BASE_DIR / "models" / "alzheimer" / "alzheimer_model_v2.keras"

RESULT_DIR = BASE_DIR / "results" / "alzheimer_v2"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# ==========================================
# 2. CHECK MODEL BACKUP
# ==========================================

if not V1_MODEL.exists():
    raise FileNotFoundError(f"V1 backup missing: {V1_MODEL}")

print("Loading V1 model...")

model = tf.keras.models.load_model(V1_MODEL)

print("V1 model loaded successfully.")

# ==========================================
# 3. PREPARE DATASET
# ==========================================

train_paths = []
train_labels = []
val_paths = []
val_labels = []
test_paths = []
test_labels = []

for label, class_name in enumerate(CLASSES):

    train_folder = TRAIN_DIR / class_name
    test_folder = TEST_DIR / class_name

    images = sorted(train_folder.glob("*.jpg"))
    test_images = sorted(test_folder.glob("*.jpg"))

    if len(images) < 2 or len(test_images) == 0:
        raise ValueError(f"Insufficient images: {class_name}")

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

print("Training:", len(train_paths))
print("Validation:", len(val_paths))
print("Testing:", len(test_paths))

# ==========================================
# 4. IMAGE PIPELINE
# ==========================================

def load_image(path, label):

    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    return image, label


def make_dataset(paths, labels, training=False):

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            len(paths),
            seed=SEED
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


train_ds = make_dataset(train_paths, train_labels, True)
val_ds = make_dataset(val_paths, val_labels)
test_ds = make_dataset(test_paths, test_labels)

# ==========================================
# 5. CLASS WEIGHTS
# ==========================================

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASSES)),
    y=np.array(train_labels)
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("\nClass weights:", class_weights)

# ==========================================
# 6. FIND MOBILENETV2 BASE MODEL
# ==========================================

base_model = None

for layer in model.layers:
    if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
        base_model = layer
        break

if base_model is None:
    raise RuntimeError(
        "MobileNetV2 base model not found inside V1 model."
    )

# ==========================================
# 7. FINE-TUNING
# ==========================================

print("\nPreparing MobileNetV2 fine-tuning...")

base_model.trainable = True

# Freeze all layers initially
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze last 30 layers, except BatchNormalization
for layer in base_model.layers[-30:]:

    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

trainable_count = sum(
    int(layer.trainable)
    for layer in base_model.layers
)

print("Trainable MobileNetV2 layers:", trainable_count)

# Lower learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 8. CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(V2_MODEL),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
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
# 9. FINE-TUNE MODEL
# ==========================================

print("\nStarting V2 fine-tuning...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

print("\nFine-tuning completed!")

# ==========================================
# 10. LOAD BEST V2 MODEL
# ==========================================

best_model = tf.keras.models.load_model(V2_MODEL)

# ==========================================
# 11. TEST EVALUATION
# ==========================================

test_loss, test_accuracy = best_model.evaluate(
    test_ds,
    verbose=1
)

print("\n========== V2 TEST RESULTS ==========")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================
# 12. CLASSIFICATION REPORT
# ==========================================

predictions = best_model.predict(test_ds, verbose=1)

predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.array(test_labels)

report = classification_report(
    true_labels,
    predicted_labels,
    labels=np.arange(len(CLASSES)),
    target_names=CLASSES,
    zero_division=0
)

print("\n========== V2 CLASSIFICATION REPORT ==========")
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

plt.title("Alzheimer's V2 Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULT_DIR / "confusion_matrix.png")
plt.close()

# ==========================================
# 14. TRAINING GRAPHS
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")

plt.title("V2 Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(RESULT_DIR / "accuracy_graph.png")
plt.close()

plt.figure(figsize=(9, 5))

plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")

plt.title("V2 Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(RESULT_DIR / "loss_graph.png")
plt.close()

# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n========== V2 FINAL SUMMARY ==========")
print("V1 backup:", V1_MODEL)
print("V2 model:", V2_MODEL)
print("Test accuracy:", f"{test_accuracy * 100:.2f}%")
print("Results folder:", RESULT_DIR)

print("\nV2 fine-tuning pipeline completed!")
