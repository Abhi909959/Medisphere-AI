
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

SOURCE_DIR = BASE_DIR / "dataset" / "alzheimer_raw"
TRAIN_DIR = BASE_DIR / "dataset" / "alzheimer_train"
TEST_DIR = BASE_DIR / "dataset" / "alzheimer_test"

CLASSES = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

# Collect images and labels
image_paths = []
labels = []

for class_name in CLASSES:
    class_dir = SOURCE_DIR / class_name

    if not class_dir.exists():
        raise FileNotFoundError(f"Missing folder: {class_dir}")

    images = list(class_dir.glob("*.jpg"))

    if not images:
        raise ValueError(f"No JPG images found in {class_dir}")

    image_paths.extend(images)
    labels.extend([class_name] * len(images))

print("Total images:", len(image_paths))

# Check destination folders are empty
for folder in [TRAIN_DIR, TEST_DIR]:
    if folder.exists() and any(folder.rglob("*.*")):
        raise RuntimeError(
            f"{folder} already contains files. "
            "Please check before running again."
        )

# Stratified 80:20 split
X_train, X_test, y_train, y_test = train_test_split(
    image_paths,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Copy images into class folders
for image, label in zip(X_train, y_train):
    destination = TRAIN_DIR / label
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, destination / image.name)

for image, label in zip(X_test, y_test):
    destination = TEST_DIR / label
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, destination / image.name)

print("\nDataset split completed!")

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))

print("\nClass-wise distribution:")

for class_name in CLASSES:
    train_count = len(list((TRAIN_DIR / class_name).glob("*.jpg")))
    test_count = len(list((TEST_DIR / class_name).glob("*.jpg")))

    print(
        f"{class_name}: "
        f"Train={train_count}, Test={test_count}"
    )

print("\nOriginal dataset remains unchanged.")
