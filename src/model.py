import torch
import torch.nn as nn
from torchvision import models

class CustomCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1,1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

def build_model(model_type: str, num_classes: int, fine_tune: bool):
    if model_type == "custom":
        return CustomCNN(num_classes)

    if model_type == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # zamroź (jeśli nie fine-tune)
        for p in m.parameters():
            p.requires_grad = fine_tune  # jeśli fine_tune=True, uczysz całość
        # zawsze wymień head
        in_features = m.fc.in_features
        m.fc = nn.Linear(in_features, num_classes)
        # head ma się uczyć zawsze:
        for p in m.fc.parameters():
            p.requires_grad = True
        return m

    raise ValueError(f"Unknown model_type: {model_type}")
