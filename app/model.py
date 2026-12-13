
import os
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(BASE_DIR / "model.pt"))
)

CLASSES_PATH = Path(
    os.getenv("CLASSES_PATH", str(BASE_DIR / "classes.txt"))
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class Food101Model:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        try:
            checkpoint = torch.load(
                MODEL_PATH,
                map_location=DEVICE,
                weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(
                MODEL_PATH,
                map_location=DEVICE
            )

        if isinstance(checkpoint, dict):

            self.classes = checkpoint.get("classes", [])

            state_dict = checkpoint.get(
                "model_state_dict",
                checkpoint.get("state_dict", checkpoint)
            )

        else:
            state_dict = checkpoint
            self.classes = []

        if not self.classes and CLASSES_PATH.exists():
            self.classes = [
                line.strip()
                for line in CLASSES_PATH.read_text().splitlines()
                if line.strip()
            ]

        if len(self.classes) != 101:
            raise ValueError(
                "Expected 101 classes. Check classes.txt or model.pt."
            )

        self.class_to_idx = {
            name: index
            for index, name in enumerate(self.classes)
        }

        self.model = models.resnet50(weights=None)

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            len(self.classes)
        )

        # Remove DataParallel prefixes if present.
        cleaned_state = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

        self.model.load_state_dict(
            cleaned_state,
            strict=True
        )

        self.model.to(DEVICE)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print("Food-101 model loaded successfully.")
        print("Device:", DEVICE)
        print("Classes:", len(self.classes))

    @torch.no_grad()
    def predict(self, image):

        image = image.convert("RGB")

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0).to(DEVICE)

        outputs = self.model(tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = probabilities.max(dim=1)

        label = self.classes[predicted_index.item()]

        return {
            "label": label,
            "confidence": round(
                confidence.item(), 6
            )
        }


_food_model = None


def load_model():

    global _food_model

    if _food_model is None:
        _food_model = Food101Model()

    return _food_model
