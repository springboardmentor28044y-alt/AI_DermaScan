import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
DATASET_PATH = "./"   # Keep your folders inside this
CLASSES = ["clear-skin", "dark-spots", "puffy-eyes", "wrinkles"]

IMG_SIZE = 224


# ------------------------------------------------------------
# 2. LOAD + RESIZE + NORMALIZE IMAGES
# ------------------------------------------------------------
def load_dataset():
    images = []
    labels = []

    for idx, class_name in enumerate(CLASSES):
        class_folder = os.path.join(DATASET_PATH, class_name)

        if not os.path.exists(class_folder):
            print(f"⚠ Folder missing: {class_name}")
            continue

        print(f"\n📂 Loading class: {class_name}")

        for file in os.listdir(class_folder):
            img_path = os.path.join(class_folder, file)

            img = cv2.imread(img_path)
            if img is None:
                print(f"❌ Skipped (not image): {file}")
                continue

            # Convert BGR → RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Resize
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # Normalize
            img = img.astype("float32") / 255.0

            images.append(img)
            labels.append(idx)

    images = np.array(images)
    labels = to_categorical(labels, num_classes=len(CLASSES))

    print("\n✔ Dataset Loaded!")
    print("Images shape :", images.shape)
    print("Labels shape :", labels.shape)

    return images, labels


# ------------------------------------------------------------
# 3. APPLY DATA AUGMENTATION
# ------------------------------------------------------------
def get_augmentor():
    print("\n🔄 Creating Image Augmentation Generator...")

    datagen = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        width_shift_range=0.1,
        height_shift_range=0.1,
        fill_mode="nearest"
    )

    return datagen


# ------------------------------------------------------------
# 4. VISUALIZE AUGMENTATION (6 samples)
# ------------------------------------------------------------
def visualize_augmentation(datagen, images):
    print("\n🖼 Showing Augmentation Preview...")

    sample = images[0].reshape((1,) + images[0].shape)

    plt.figure(figsize=(8, 4))
    i = 1

    for batch in datagen.flow(sample, batch_size=1):
        plt.subplot(2, 3, i)
        plt.imshow(batch[0])
        plt.axis("off")
        
        i += 1
        if i == 7:
            break

    plt.show()


# ------------------------------------------------------------
# 5. SAVE PROCESSED DATA
# ------------------------------------------------------------
def save_data(images, labels):
    np.save("X.npy", images)
    np.save("y.npy", labels)

    print("\n💾 Saved processed dataset:")
    print("  → X.npy")
    print("  → y.npy")


# ------------------------------------------------------------
# MAIN EXECUTION PIPELINE
# ------------------------------------------------------------
if __name__ == "__main__":
    images, labels = load_dataset()

    datagen = get_augmentor()
    visualize_augmentation(datagen, images)

    save_data(images, labels)

    print("\n🎉 Module-2 Completed! You’re ready for Module-3: Model Training.")