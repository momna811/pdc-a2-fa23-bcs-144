
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm


# ============================================================
# STUDENT CONFIGURATION
# ============================================================

STUDENT_ID = "FA23-BCS-144"
STUDENT_NAME = "MOMINA KHALID"

SEED = 834313435
DATASET = "dansbecker/food-101"

TRAIN_FRAC = 0.70
TEST_FRAC = 0.20

EPOCHS = 15
BATCH_SIZE = 64
NUM_WORKERS = 4
LEARNING_RATE = 0.01

MODEL_VERSION = "food101-resnet50-v1"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_COUNT = torch.cuda.device_count()

OUTPUT_DIR = Path("/kaggle/working")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True


# ============================================================
# FIND FOOD-101 DATASET
# ============================================================

POSSIBLE_DATA_DIRS = [
    Path("/kaggle/input/datasets/dansbecker/food-101/food-101/food-101"),
    Path("/kaggle/input/food-101/food-101"),
    Path("/kaggle/input/food-101"),
]

DATA_DIR = None

for candidate in POSSIBLE_DATA_DIRS:
    if (candidate / "meta" / "classes.txt").exists():
        DATA_DIR = candidate
        break

if DATA_DIR is None:
    raise FileNotFoundError(
        "Food-101 dataset not found. Check the Kaggle dataset attachment."
    )

IMAGE_DIR = DATA_DIR / "images"
META_DIR = DATA_DIR / "meta"

print("Dataset:", DATA_DIR)
print("Device:", DEVICE)
print("GPU count:", GPU_COUNT)

for i in range(GPU_COUNT):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")


# ============================================================
# EXACT DETERMINISTIC SPLIT
# Same algorithm as the supplied split.py
# ============================================================

def create_split():
    classes = [
        line.strip()
        for line in open(META_DIR / "classes.txt")
        if line.strip()
    ]

    per_class = {c: [] for c in classes}

    for filename in ("train.txt", "test.txt"):
        with open(META_DIR / filename) as f:
            for line in f:
                item = line.strip()
                if item:
                    per_class[item.split("/")[0]].append(item)

    train_items = []
    test_items = []
    reserved_items = []

    for class_index, class_name in enumerate(sorted(classes)):
        items = sorted(per_class[class_name])

        random.Random(SEED * 1000 + class_index).shuffle(items)

        a = round(len(items) * TRAIN_FRAC)
        b = round(len(items) * (TRAIN_FRAC + TEST_FRAC))

        train_items += items[:a]
        test_items += items[a:b]
        reserved_items += items[b:]

    return sorted(classes), train_items, test_items, reserved_items


classes, train_items, test_items, reserved_items = create_split()

print("\nSplit verification")
print("Classes:", len(classes))
print("Training images:", len(train_items))
print("Testing images:", len(test_items))
print("Reserved images:", len(reserved_items))

assert len(classes) == 101
assert len(train_items) == 70700
assert len(test_items) == 20200
assert len(reserved_items) == 10100


# ============================================================
# DATA TRANSFORMS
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


# ============================================================
# FOOD-101 DATASET CLASS
# ============================================================

class Food101Dataset(Dataset):

    def __init__(self, items, class_names, transform=None):
        self.items = items
        self.class_names = class_names
        self.class_to_idx = {
            name: index
            for index, name in enumerate(class_names)
        }
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]

        class_name, image_id = item.split("/")

        image_path = (
            IMAGE_DIR / class_name / f"{image_id}.jpg"
        )

        image = Image.open(image_path).convert("RGB")

        label = self.class_to_idx[class_name]

        if self.transform:
            image = self.transform(image)

        return image, label


train_dataset = Food101Dataset(
    train_items,
    classes,
    train_transform
)

test_dataset = Food101Dataset(
    test_items,
    classes,
    test_transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# RESNET-50 MODEL
# ============================================================

print("\nLoading pretrained ResNet-50...")

weights = models.ResNet50_Weights.IMAGENET1K_V2

model = models.resnet50(weights=weights)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model = model.to(DEVICE)

if GPU_COUNT > 1:
    print(f"Using DataParallel across {GPU_COUNT} GPUs")
    model = nn.DataParallel(model)


# ============================================================
# LOSS, OPTIMIZER AND SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=5,
    gamma=0.1
)

scaler = torch.cuda.amp.GradScaler(
    enabled=torch.cuda.is_available()
)


# ============================================================
# TRAINING AND EVALUATION
# ============================================================

def train_one_epoch(epoch):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{EPOCHS} Training"
    )

    for images, labels in progress:

        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(
            enabled=torch.cuda.is_available()
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / total:.4f}",
            accuracy=f"{100 * correct / total:.2f}%"
        )

    return (
        running_loss / total,
        100 * correct / total
    )


@torch.no_grad()
def evaluate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        test_loader,
        desc="Testing"
    )

    for images, labels in progress:

        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        with torch.cuda.amp.autocast(
            enabled=torch.cuda.is_available()
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            accuracy=f"{100 * correct / total:.2f}%"
        )

    return (
        running_loss / total,
        100 * correct / total
    )


# ============================================================
# COMPLETE TRAINING
# ============================================================

start_time = time.time()

best_accuracy = 0.0
best_state = None
history = []

for epoch in range(1, EPOCHS + 1):

    print("\n" + "=" * 65)
    print(f"STUDENT: {STUDENT_ID}")
    print(f"EPOCH {epoch}/{EPOCHS}")
    print("=" * 65)

    epoch_start = time.time()

    train_loss, train_accuracy = train_one_epoch(epoch)

    test_loss, test_accuracy = evaluate()

    scheduler.step()

    epoch_minutes = (time.time() - epoch_start) / 60

    print("\nEPOCH RESULTS")
    print("-" * 65)
    print(f"Epoch: {epoch}/{EPOCHS}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Testing Loss: {test_loss:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.2f}%")
    print(f"Epoch Time: {epoch_minutes:.2f} minutes")

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "epoch_minutes": epoch_minutes
    })

    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy

        source_model = (
            model.module if isinstance(model, nn.DataParallel)
            else model
        )

        best_state = {
            key: value.detach().cpu().clone()
            for key, value in source_model.state_dict().items()
        }

    print("-" * 65)
    print(f"Best Accuracy So Far: {best_accuracy:.2f}%")


# ============================================================
# SAVE FINAL MODEL AND METRICS
# ============================================================

total_minutes = (time.time() - start_time) / 60

if best_state is None:
    raise RuntimeError("Training did not produce a model checkpoint.")

checkpoint = {
    "architecture": "resnet50",
    "model_state_dict": best_state,
    "classes": classes,
    "student_id": STUDENT_ID,
    "model_version": MODEL_VERSION
}

torch.save(
    checkpoint,
    OUTPUT_DIR / "model.pt"
)

(OUTPUT_DIR / "classes.txt").write_text(
    "\n".join(classes) + "\n"
)

metrics = {
    "accuracy": round(best_accuracy / 100, 6),
    "model_version": MODEL_VERSION,
    "trained_on_batch": "initial",
    "gpus": GPU_COUNT,
    "train_minutes": round(total_minutes, 2),
    "student_id": STUDENT_ID,
    "epochs": EPOCHS,
    "classes": len(classes),
    "training_images": len(train_items),
    "testing_images": len(test_items),
    "reserved_images": len(reserved_items),
    "history": history
}

with open(OUTPUT_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n" + "=" * 65)
print("TRAINING COMPLETED")
print("=" * 65)
print("Student:", STUDENT_ID)
print("Best testing accuracy:", f"{best_accuracy:.2f}%")
print("Total training minutes:", round(total_minutes, 2))
print("GPUs:", GPU_COUNT)
print("Saved files:")
print(OUTPUT_DIR / "model.pt")
print(OUTPUT_DIR / "metrics.json")
print(OUTPUT_DIR / "classes.txt")
