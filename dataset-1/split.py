import os
import shutil
import random

BASE_DIR = r"C:\Users\lenov\OneDrive\Desktop\dataset-1"

CLASSES = ["clear-skin", "dark-spots", "puffy-eyes", "wrinkles"]

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

for cls in CLASSES:
    source = os.path.join(BASE_DIR, cls)

    train_target = os.path.join(TRAIN_DIR, cls)
    val_target = os.path.join(VAL_DIR, cls)

    os.makedirs(train_target, exist_ok=True)
    os.makedirs(val_target, exist_ok=True)

    images = os.listdir(source)
    random.shuffle(images)

    split_point = int(0.8 * len(images))
    train_imgs = images[:split_point]
    val_imgs = images[split_point:]

    for img in train_imgs:
        shutil.copy(os.path.join(source, img), train_target)

    for img in val_imgs:
        shutil.copy(os.path.join(source, img), val_target)

print("Dataset split completed!")
