import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from src.config import TrainConfig
from src.data_loader import get_loaders
from src.model import build_model

def run_eval(cfg: TrainConfig, weights_path="outputs/best_model.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, test_loader, class_to_idx = get_loaders(cfg.data_dir, cfg.img_size, cfg.batch_size, cfg.num_workers)
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    model = build_model(cfg.model_type, cfg.num_classes, cfg.fine_tune).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            p = torch.argmax(logits, dim=1).cpu().numpy().tolist()
            preds.extend(p)
            targets.extend(y.numpy().tolist())

    labels = list(range(len(idx_to_class)))
    report = classification_report(targets, preds, target_names=[idx_to_class[i] for i in labels])
    print(report)

    cm = confusion_matrix(targets, preds, labels=labels)
    os.makedirs("outputs", exist_ok=True)

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig("outputs/confusion_matrix.png", dpi=200, bbox_inches="tight")
    print("Saved outputs/confusion_matrix.png")

if __name__ == "__main__":
    cfg = TrainConfig()
    run_eval(cfg)
