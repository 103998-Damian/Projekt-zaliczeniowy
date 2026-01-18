from dataclasses import dataclass

@dataclass
class TrainConfig:
    data_dir: str = "data/processed"
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 0
    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42

    # custom cnn vs transfer
    model_type: str = "custom"   # "custom" or "resnet18"
    fine_tune: bool = True       # dla transfer learning
    num_classes: int = 6         # dopasuj do datasetu
