import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.pytorch

from src.config import TrainConfig
from src.data_loader import get_loaders
from src.model import build_model

def run_train(cfg: TrainConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(cfg.seed)

    train_loader, val_loader, _, class_to_idx = get_loaders(
        cfg.data_dir, cfg.img_size, cfg.batch_size, cfg.num_workers
    )

    model = build_model(cfg.model_type, cfg.num_classes, cfg.fine_tune).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=cfg.lr, weight_decay=cfg.weight_decay)

    mlflow.set_experiment("image-classification-mlops")

    with mlflow.start_run(run_name=f"{cfg.model_type}_finetune={cfg.fine_tune}"):
        mlflow.log_params({
            "model_type": cfg.model_type,
            "fine_tune": cfg.fine_tune,
            "img_size": cfg.img_size,
            "batch_size": cfg.batch_size,
            "epochs": cfg.epochs,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "num_classes": cfg.num_classes,
            "device": device
        })
        mlflow.log_dict(class_to_idx, "class_to_idx.json")

        best_val_acc = 0.0
        best_path = "outputs/best_model.pt"
        os.makedirs("outputs", exist_ok=True)

        for epoch in range(cfg.epochs):
            t0 = time.time()
            model.train()
            train_losses = []
            train_preds, train_targets = [], []

            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())
                train_preds.extend(torch.argmax(logits, dim=1).detach().cpu().tolist())
                train_targets.extend(y.detach().cpu().tolist())

            train_acc = accuracy_score(train_targets, train_preds)
            train_loss = sum(train_losses) / max(1, len(train_losses))

            # val
            model.eval()
            val_losses = []
            val_preds, val_targets = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    loss = criterion(logits, y)
                    val_losses.append(loss.item())
                    val_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
                    val_targets.extend(y.cpu().tolist())

            val_acc = accuracy_score(val_targets, val_preds)
            val_loss = sum(val_losses) / max(1, len(val_losses))
            dt = time.time() - t0

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch_time_sec": dt
            }, step=epoch)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_path)

        mlflow.log_artifact(best_path)

    print(f"Done. Best val acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    cfg = TrainConfig()
    run_train(cfg)
