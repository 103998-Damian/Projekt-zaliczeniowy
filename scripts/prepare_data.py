from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split

RAW_ROOT = Path("data/raw/intel-image-classification")
OUT_ROOT = Path("data/processed")

TRAIN_SRC = RAW_ROOT / "seg_train"
TEST_SRC  = RAW_ROOT / "seg_test"

classes = [d.name for d in TRAIN_SRC.iterdir() if d.is_dir()]

print("Classes:", classes)

# train / val
for cls in classes:
    images = list((TRAIN_SRC / cls).glob("*.jpg"))

    train_imgs, val_imgs = train_test_split(
        images, test_size=0.2, random_state=42
    )

    for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
        out_dir = OUT_ROOT / split / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy(img, out_dir / img.name)

# test
for cls in classes:
    out_dir = OUT_ROOT / "test" / cls
    out_dir.mkdir(parents=True, exist_ok=True)
    for img in (TEST_SRC / cls).glob("*.jpg"):
        shutil.copy(img, out_dir / img.name)

print("✅ Dataset prepared in data/processed/")
