
# ============================================================
# FOOD101 - PDC ASSIGNMENT 2
# SELF-CONTAINED TRAINING CELL
# Student: FA23-BCS-144
# ResNet50 | 2 epochs | 2 x T4
# ============================================================

import os
import json
import time
import random
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from PIL import Image
from tqdm.auto import tqdm
from IPython.display import display, FileLink, Markdown

# ============================================================
# 1. CONFIGURATION
# ============================================================

STUDENT_ID = "FA23-BCS-144"

SEED = 834313435
EPOCHS = 2
BATCH_SIZE = 32
NUM_WORKERS = 2

TRAIN_FRAC = 0.70
TEST_FRAC = 0.20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_COUNT = torch.cuda.device_count()

WORK = Path("/kaggle/working")

print("=" * 65)
print("FOOD101 TRAINING")
print("=" * 65)
print("Student:", STUDENT_ID)
print("Device:", DEVICE)
print("GPU count:", GPU_COUNT)

for i in range(GPU_COUNT):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

if GPU_COUNT != 2:
    raise RuntimeError(
        "This assignment requires 2 Kaggle T4 GPUs. "
        "Enable GPU T4 x2 in Notebook Settings."
    )

# ============================================================
# 2. FIND DATASET AUTOMATICALLY
# ============================================================

DATA_CANDIDATES = [
    Path("/kaggle/input/datasets/dansbecker/food-101/food-101/food-101"),
    Path("/kaggle/input/food-101/food-101"),
    Path("/kaggle/input/food-101"),
]

DATA_DIR = None

for candidate in DATA_CANDIDATES:
    if (candidate / "images").is_dir() and (
        candidate / "meta" / "classes.txt"
    ).is_file():
        DATA_DIR = candidate
        break

if DATA_DIR is None:
    raise FileNotFoundError(
        "Food101 dataset not found. Available Kaggle inputs:\n"
        + "\n".join(str(p) for p in Path("/kaggle/input").iterdir())
    )

IMAGE_DIR = DATA_DIR / "images"
META_DIR = DATA_DIR / "meta"

print("\nDataset:", DATA_DIR)

# ============================================================
# 3. LOAD CLASSES AND REBUILD EXACT SPLIT
# ============================================================

classes = [
    line.strip()
    for line in (META_DIR / "classes.txt").read_text().splitlines()
    if line.strip()
]

assert len(classes) == 101, f"Expected 101 classes, got {len(classes)}"

class_to_idx = {
    name: idx for idx, name in enumerate(classes)
}

per_class = {name: [] for name in classes}

for metadata_file in ["train.txt", "test.txt"]:

    metadata_path = META_DIR / metadata_file

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with open(metadata_path) as f:
        for line in f:
            item = line.strip()

            if item:
                class_name = item.split("/")[0]

                if class_name not in per_class:
                    raise ValueError(f"Unknown class: {class_name}")

                per_class[class_name].append(item)

train = []
test = []
reserved = []

for class_index, class_name in enumerate(sorted(classes)):

    ids = sorted(per_class[class_name])

    # Same deterministic stratified shuffle used by split.py.
    random.Random(SEED * 1000 + class_index).shuffle(ids)

    a = round(len(ids) * TRAIN_FRAC)
    b = round(len(ids) * (TRAIN_FRAC + TEST_FRAC))

    train.extend(ids[:a])
    test.extend(ids[a:b])
    reserved.extend(ids[b:])

print("\nDataset split:")
print("Training:", len(train))
print("Testing:", len(test))
print("Reserved:", len(reserved))
print("Classes:", len(classes))

assert len(train) == 70700
assert len(test) == 20200
assert len(reserved) == 10100

# Save labels and split files immediately.
(WORK / "classes.txt").write_text("\n".join(classes))
(WORK / "train.txt").write_text("\n".join(train))
(WORK / "test.txt").write_text("\n".join(test))

# ============================================================
# 4. DATASET CLASS
# ============================================================

class Food101Dataset(Dataset):

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_id = self.samples[index]

        image_path = IMAGE_DIR / (image_id + ".jpg")

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        label_name = image_id.split("/")[0]
        label = class_to_idx[label_name]

        if self.transform:
            image = self.transform(image)

        return image, label


# ============================================================
# 5. TRANSFORMS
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

train_dataset = Food101Dataset(train, train_transform)
test_dataset = Food101Dataset(test, test_transform)

# ============================================================
# 6. MEMORY-CONTROLLED DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False,
    persistent_workers=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=False
)

print("\nTraining batches:", len(train_loader))
print("Testing batches:", len(test_loader))
print("Batch size:", BATCH_SIZE)

# ============================================================
# 7. LOAD IMAGENET-PRETRAINED RESNET50
# ============================================================

print("\nLoading pretrained ResNet50...")

model = models.resnet50(
    weights=ResNet50_Weights.IMAGENET1K_V2
)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model = model.to(DEVICE)

model = nn.DataParallel(model)

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=0.0001
)

scaler = torch.amp.GradScaler("cuda")

# ============================================================
# 8. SAFE CHECKPOINT SAVING
# ============================================================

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


MODEL_PATH = WORK / "model.pt"
LATEST_PATH = WORK / "model_latest.pt"
METRICS_PATH = WORK / "metrics.json"

# ============================================================
# 9. EVALUATION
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

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# ============================================================
# 10. TRAINING
# ============================================================

best_accuracy = 0.0
best_loss = None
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

        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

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

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / total:.4f}",
            accuracy=f"{100 * correct / total:.2f}%"
        )

    train_loss = running_loss / total
    train_accuracy = correct / total

    test_loss, test_accuracy = evaluate()

    epoch_minutes = (time.time() - epoch_start) / 60

    print("\n" + "=" * 60)
    print(f"EPOCH {epoch + 1}/{EPOCHS} RESULTS")
    print("=" * 60)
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

    # Always preserve the latest completed epoch.
    state = get_state_dict()
    safe_save(state, LATEST_PATH)

    # Preserve the best model.
    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy
        best_loss = test_loss

        safe_save(state, MODEL_PATH)

        print("Best model checkpoint updated.")

    # Save metrics after each epoch.
    metrics = {
        "student_id": STUDENT_ID,
        "accuracy": best_accuracy,
        "model_version": "build-1",
        "trained_on_batch": "none",
        "gpus": GPU_COUNT,
        "train_minutes": round(
            (time.time() - total_start) / 60, 2
        )
    }

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=4)
    )

    # Release temporary GPU memory.
    del state
    torch.cuda.empty_cache()

    print(f"Best accuracy so far: {best_accuracy * 100:.2f}%")

# ============================================================
# 11. FINALIZE FILES
# ============================================================

total_minutes = (time.time() - total_start) / 60

metrics = {
    "student_id": STUDENT_ID,
    "accuracy": best_accuracy,
    "model_version": "build-1",
    "trained_on_batch": "none",
    "gpus": GPU_COUNT,
    "train_minutes": round(total_minutes, 2)
}

METRICS_PATH.write_text(
    json.dumps(metrics, indent=4)
)

history_path = WORK / "training_history.json"

history_path.write_text(
    json.dumps(epoch_history, indent=4)
)

# ============================================================
# 12. CREATE DOWNLOADABLE ZIP
# ============================================================

ZIP_PATH = WORK / "food101_final_model.zip"

with ZipFile(ZIP_PATH, "w", ZIP_DEFLATED) as archive:

    archive.write(MODEL_PATH, "model.pt")
    archive.write(WORK / "classes.txt", "classes.txt")
    archive.write(METRICS_PATH, "metrics.json")
    archive.write(history_path, "training_history.json")

# ============================================================
# 13. VERIFY AND DISPLAY DOWNLOAD LINKS
# ============================================================

print("\n" + "=" * 65)
print("TRAINING COMPLETED")
print("=" * 65)

print("Best accuracy:", f"{best_accuracy * 100:.2f}%")
print("Training time:", f"{total_minutes:.2f} minutes")

for filename in [
    "model.pt",
    "classes.txt",
    "metrics.json",
    "training_history.json",
    "food101_final_model.zip"
]:
    file_path = WORK / filename
    print(
        f"{filename}: "
        f"{file_path.stat().st_size / (1024 * 1024):.2f} MB"
    )

print("\nDOWNLOAD YOUR FILES:")

# FileLink creates the notebook's file-download links.
os.chdir(WORK)

display(Markdown("## Individual downloads"))

for filename in [
    "model.pt",
    "classes.txt",
    "metrics.json",
    "food101_final_model.zip"
]:
    display(FileLink(filename))

print("\nAll files saved in:", WORK)
