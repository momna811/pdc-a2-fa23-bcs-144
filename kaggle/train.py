
# ============================================================
# FOOD101 - PDC ASSIGNMENT 2
# AUTOMATED INITIAL TRAINING + INCREMENTAL RETRAINING
# Student: FA23-BCS-144
# Model: ResNet50 | Kaggle T4 x2
# ============================================================

import os
import csv
import json
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from PIL import Image
from tqdm.auto import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

STUDENT_ID = "FA23-BCS-144"
SEED = 834313435

INITIAL_EPOCHS = 15
RETRAIN_EPOCHS = 5
REPLAY_COUNT = 30000

BATCH_SIZE = 32
NUM_WORKERS = 2

TRAIN_FRAC = 0.70
TEST_FRAC = 0.20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_COUNT = torch.cuda.device_count()

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

WORK.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 70)
print("FOOD101 AUTOMATED TRAINING PIPELINE")
print("=" * 70)
print("Student:", STUDENT_ID)
print("Device:", DEVICE)
print("GPU count:", GPU_COUNT)

for i in range(GPU_COUNT):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

if GPU_COUNT != 2:
    raise RuntimeError(
        "This assignment requires 2 Kaggle T4 GPUs. "
        "Enable GPU T4 x2 in Kaggle notebook settings."
    )


# ============================================================
# 2. FIND FOOD-101 DATASET
# ============================================================

def find_food_dataset():

    candidates = [
        Path("/kaggle/input/datasets/dansbecker/food-101/food-101/food-101"),
        Path("/kaggle/input/datasets/dansbecker/food-101"),
        Path("/kaggle/input/food-101/food-101"),
        Path("/kaggle/input/food-101"),
    ]

    for candidate in candidates:
        if (
            (candidate / "images").is_dir()
            and (candidate / "meta" / "classes.txt").is_file()
        ):
            return candidate

    for path in INPUT.rglob("classes.txt"):
        candidate = path.parent.parent

        if (
            (candidate / "images").is_dir()
            and (candidate / "meta").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Food-101 dataset not found under /kaggle/input."
    )


DATA_DIR = find_food_dataset()
IMAGE_DIR = DATA_DIR / "images"
META_DIR = DATA_DIR / "meta"

print("\nFood-101 dataset:", DATA_DIR)


# ============================================================
# 3. REBUILD THE EXACT STUDENT SPLIT
# ============================================================

classes = [
    line.strip()
    for line in (META_DIR / "classes.txt").read_text().splitlines()
    if line.strip()
]

if len(classes) != 101:
    raise ValueError(f"Expected 101 classes, found {len(classes)}")

class_to_idx = {
    name: index for index, name in enumerate(classes)
}

per_class = {name: [] for name in classes}

for metadata_file in ("train.txt", "test.txt"):

    metadata_path = META_DIR / metadata_file

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with open(metadata_path, encoding="utf-8") as file:
        for line in file:

            image_id = line.strip()

            if not image_id:
                continue

            class_name = image_id.split("/")[0]

            if class_name not in class_to_idx:
                raise ValueError(
                    f"Unknown class in Food-101 metadata: {class_name}"
                )

            per_class[class_name].append(image_id)


train_ids = []
test_ids = []
reserved_ids = []

for class_index, class_name in enumerate(sorted(classes)):

    image_ids = sorted(per_class[class_name])

    random.Random(
        SEED * 1000 + class_index
    ).shuffle(image_ids)

    a = round(len(image_ids) * TRAIN_FRAC)
    b = round(len(image_ids) * (TRAIN_FRAC + TEST_FRAC))

    train_ids.extend(image_ids[:a])
    test_ids.extend(image_ids[a:b])
    reserved_ids.extend(image_ids[b:])


print("\nDataset split:")
print("Training images:", len(train_ids))
print("Testing images:", len(test_ids))
print("Reserved images:", len(reserved_ids))
print("Classes:", len(classes))

assert len(train_ids) == 70700
assert len(test_ids) == 20200
assert len(reserved_ids) == 10100

(WORK / "classes.txt").write_text("\n".join(classes))
(WORK / "train.txt").write_text("\n".join(train_ids))
(WORK / "test.txt").write_text("\n".join(test_ids))


# ============================================================
# 4. FIND BATCH AND CHECKPOINT INPUTS
# ============================================================

def find_batch_csv():

    candidates = sorted(
        INPUT.rglob("batch_*.csv")
    )

    if not candidates:
        return None

    # The grader's latest batch should be the most recent batch.
    return candidates[-1]


def find_checkpoint():

    candidates = list(INPUT.rglob("model.pt"))

    # Ignore any accidental files in the working directory.
    candidates = [
        path for path in candidates
        if path.is_file()
    ]

    if not candidates:
        return None

    # Checkpoint dataset should provide a model.pt.
    return candidates[0]


BATCH_PATH = find_batch_csv()
CHECKPOINT_PATH = find_checkpoint()

RETRAINING = BATCH_PATH is not None

if RETRAINING and CHECKPOINT_PATH is None:
    raise FileNotFoundError(
        "A new batch was found, but no previous model.pt checkpoint "
        "was found. Attach the private checkpoint dataset in "
        "kernel-metadata.json."
    )

if RETRAINING:

    MODE = "RETRAINING"
    EPOCHS = RETRAIN_EPOCHS

    BATCH_NAME = BATCH_PATH.stem

    print("\nMODE: RETRAINING")
    print("New batch:", BATCH_PATH)
    print("Previous checkpoint:", CHECKPOINT_PATH)

else:

    if CHECKPOINT_PATH is not None:
        raise RuntimeError(
            "A checkpoint exists but no batch_*.csv was found. "
            "This is not a valid grader retraining run."
        )

    MODE = "INITIAL TRAINING"
    EPOCHS = INITIAL_EPOCHS
    BATCH_NAME = "none"

    print("\nMODE: INITIAL TRAINING")
    print("No batch or previous checkpoint found.")


# ============================================================
# 5. LOAD PREVIOUS METRICS DURING RETRAINING
# ============================================================

previous_metrics = {}

if RETRAINING:

    metrics_candidates = list(
        CHECKPOINT_PATH.parent.rglob("metrics.json")
    )

    if not metrics_candidates:
        raise FileNotFoundError(
            "Checkpoint model.pt exists but its metrics.json "
            "was not found in the checkpoint dataset."
        )

    with open(metrics_candidates[0], encoding="utf-8") as file:
        previous_metrics = json.load(file)

    if previous_metrics.get("student_id") != STUDENT_ID:
        raise ValueError(
            "Checkpoint student_id does not match this student."
        )

    ORIGINAL_GPUS = int(previous_metrics["gpus"])
    ORIGINAL_TRAIN_MINUTES = float(
        previous_metrics["train_minutes"]
    )

    if ORIGINAL_GPUS != 2:
        raise ValueError("Previous model does not record 2 GPUs.")

    if not 30 <= ORIGINAL_TRAIN_MINUTES <= 90:
        raise ValueError(
            "Previous first-training time is outside the "
            "assignment's required 30-90 minute range."
        )

else:

    ORIGINAL_GPUS = GPU_COUNT
    ORIGINAL_TRAIN_MINUTES = None


# ============================================================
# 6. READ NEW BATCH CSV
# ============================================================

batch_samples = []

if RETRAINING:

    with open(BATCH_PATH, newline="", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        required_columns = {"image_id", "label"}

        if not reader.fieldnames or not required_columns.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                "Batch CSV must contain image_id and label columns."
            )

        for row in reader:

            image_id = row["image_id"].strip()
            label_name = row["label"].strip()

            if not image_id or not label_name:
                raise ValueError("Empty image_id or label in batch CSV.")

            if label_name not in class_to_idx:
                raise ValueError(
                    f"Unknown batch label: {label_name}"
                )

            image_path = IMAGE_DIR / (image_id + ".jpg")

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Batch image not found in Food-101: {image_id}"
                )

            # Use the CSV label, not the image ID's class.
            batch_samples.append(
                (image_id, class_to_idx[label_name])
            )

    if not batch_samples:
        raise ValueError("The batch CSV contains no training rows.")

    print("\nNew batch rows:", len(batch_samples))


# ============================================================
# 7. CREATE REPLAY DATA
# ============================================================

if RETRAINING:

    batch_image_ids = {
        image_id for image_id, _ in batch_samples
    }

    replay_candidates = [
        image_id for image_id in train_ids
        if image_id not in batch_image_ids
    ]

    if len(replay_candidates) < REPLAY_COUNT:
        raise ValueError("Not enough images available for replay.")

    replay_ids = random.Random(SEED).sample(
        replay_candidates,
        REPLAY_COUNT
    )

    replay_samples = [
        (image_id, class_to_idx[image_id.split("/")[0]])
        for image_id in replay_ids
    ]

    training_samples = batch_samples + replay_samples

    random.Random(SEED + 1).shuffle(training_samples)

    print("New batch samples:", len(batch_samples))
    print("Replay samples:", len(replay_samples))
    print("Total retraining samples:", len(training_samples))

else:

    training_samples = [
        (image_id, class_to_idx[image_id.split("/")[0]])
        for image_id in train_ids
    ]

    print("Initial training samples:", len(training_samples))


# ============================================================
# 8. DATASET CLASS
# ============================================================

class Food101Dataset(Dataset):

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_id, label = self.samples[index]

        image_path = IMAGE_DIR / (image_id + ".jpg")

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ============================================================
# 9. IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


train_dataset = Food101Dataset(
    training_samples,
    train_transform
)

test_samples = [
    (image_id, class_to_idx[image_id.split("/")[0]])
    for image_id in test_ids
]

test_dataset = Food101Dataset(
    test_samples,
    test_transform
)


# ============================================================
# 10. DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False
)

print("\nTraining batches:", len(train_loader))
print("Testing batches:", len(test_loader))
print("Batch size:", BATCH_SIZE)


# ============================================================
# 11. BUILD MODEL
# ============================================================

print("\nCreating ResNet50...")

if RETRAINING:

    # Retraining starts from the previous trained model.
    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    state = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)

    del state

    print("Previous checkpoint loaded successfully.")

else:

    # First training starts from ImageNet weights.
    model = models.resnet50(
        weights=ResNet50_Weights.IMAGENET1K_V2
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    print("ImageNet-pretrained ResNet50 loaded.")


model = model.to(DEVICE)
model = nn.DataParallel(model)

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01 if not RETRAINING else 0.001,
    momentum=0.9,
    weight_decay=0.0001
)

scaler = torch.amp.GradScaler("cuda")


# ============================================================
# 12. OUTPUT FILES AND CHECKPOINT SAVING
# ============================================================

MODEL_PATH = WORK / "model.pt"
LATEST_PATH = WORK / "model_latest.pt"
METRICS_PATH = WORK / "metrics.json"


def get_state_dict():

    return {
        key: value.detach().cpu()
        for key, value in model.module.state_dict().items()
    }


def safe_save(state, destination):

    destination = Path(destination)

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    torch.save(state, temporary)
    os.replace(temporary, destination)


# Preserve the existing checkpoint immediately.
# If no retraining epoch improves accuracy, the valid
# previous model is still returned as the candidate.

if RETRAINING:
    safe_save(
        model.module.state_dict(),
        MODEL_PATH
    )


# ============================================================
# 13. EVALUATION
# ============================================================

def evaluate():

    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.inference_mode():

        for images, labels in tqdm(
            test_loader,
            desc="Evaluating",
            leave=False
        ):

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            total += labels.size(0)

    return (
        total_loss / total,
        correct / total
    )


# ============================================================
# 14. INITIAL BASELINE FOR RETRAINING
# ============================================================

if RETRAINING:

    baseline_loss, baseline_accuracy = evaluate()

    best_accuracy = baseline_accuracy
    best_loss = baseline_loss

    print("\nPrevious model baseline:")
    print(f"Test accuracy: {best_accuracy * 100:.2f}%")

else:

    best_accuracy = 0.0
    best_loss = None


# ============================================================
# 15. TRAINING LOOP
# ============================================================

total_start = time.time()
epoch_history = []

for epoch in range(EPOCHS):

    epoch_start = time.time()

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for images, labels in progress:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / total:.4f}",
            accuracy=f"{100 * correct / total:.2f}%"
        )

    train_loss = running_loss / total
    train_accuracy = correct / total

    test_loss, test_accuracy = evaluate()

    epoch_minutes = (
        time.time() - epoch_start
    ) / 60

    print("\n" + "=" * 65)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 65)

    print(f"Training loss: {train_loss:.4f}")
    print(f"Training accuracy: {train_accuracy * 100:.2f}%")
    print(f"Testing loss: {test_loss:.4f}")
    print(f"Testing accuracy: {test_accuracy * 100:.2f}%")
    print(f"Epoch time: {epoch_minutes:.2f} minutes")

    epoch_history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "minutes": round(epoch_minutes, 2)
    })

    # Save the latest completed epoch.
    state = get_state_dict()

    safe_save(state, LATEST_PATH)

    # Save only when test accuracy improves.
    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy
        best_loss = test_loss

        safe_save(state, MODEL_PATH)

        print("Best model checkpoint updated.")

    del state
    torch.cuda.empty_cache()

    print(
        f"Best test accuracy: {best_accuracy * 100:.2f}%"
    )


# ============================================================
# 16. FINAL METRICS
# ============================================================

total_minutes = (
    time.time() - total_start
) / 60

if RETRAINING:

    # Keep first full-training details unchanged.
    final_gpus = ORIGINAL_GPUS
    final_train_minutes = ORIGINAL_TRAIN_MINUTES

    model_version = (
        f"build-{os.environ.get('BUILD_NUMBER', BATCH_NAME)}"
    )

    trained_on_batch = BATCH_NAME

else:

    final_gpus = GPU_COUNT
    final_train_minutes = round(total_minutes, 2)

    model_version = "build-1"
    trained_on_batch = "none"


metrics = {
    "student_id": STUDENT_ID,
    "accuracy": round(float(best_accuracy), 6),
    "model_version": model_version,
    "trained_on_batch": trained_on_batch,
    "gpus": final_gpus,
    "train_minutes": final_train_minutes
}

METRICS_PATH.write_text(
    json.dumps(metrics, indent=4)
)

(WORK / "training_history.json").write_text(
    json.dumps(epoch_history, indent=4)
)


# ============================================================
# 17. FINAL VALIDATION
# ============================================================

if not MODEL_PATH.is_file():
    raise RuntimeError("model.pt was not generated.")

if not (WORK / "classes.txt").is_file():
    raise RuntimeError("classes.txt was not generated.")

if not METRICS_PATH.is_file():
    raise RuntimeError("metrics.json was not generated.")

if not 0.0 <= metrics["accuracy"] <= 1.0:
    raise ValueError("Invalid final accuracy.")

if RETRAINING and metrics["trained_on_batch"] == "none":
    raise RuntimeError("Retraining batch name was not recorded.")

print("\n" + "=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print("Mode:", MODE)
print("Accuracy:", f"{metrics['accuracy'] * 100:.2f}%")
print("Model version:", metrics["model_version"])
print("Trained on batch:", metrics["trained_on_batch"])
print("Recorded GPUs:", metrics["gpus"])
print("Recorded first-training minutes:", metrics["train_minutes"])
print("Actual run minutes:", round(total_minutes, 2))

for filename in [
    "model.pt",
    "classes.txt",
    "metrics.json",
    "training_history.json"
]:

    path = WORK / filename

    print(
        f"{filename}: "
        f"{path.stat().st_size / (1024 * 1024):.2f} MB"
    )

print("\nOutput directory:", WORK)
