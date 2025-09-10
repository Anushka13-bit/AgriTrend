import os
import zipfile
import shutil
import random
from sklearn.model_selection import train_test_split

# Step 1: Download dataset from Kaggle
print("📥 Downloading dataset from Kaggle...")
os.system("kaggle datasets download -d vipoooool/new-plant-diseases-dataset -p ./data")

# Step 2: Unzip dataset
print("📦 Extracting dataset...")
with zipfile.ZipFile("./data/new-plant-diseases-dataset.zip", 'r') as zip_ref:
    zip_ref.extractall("./data")

# Dataset paths
dataset_dir = "./data/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"
train_dir = os.path.join(dataset_dir, "train")
valid_dir = os.path.join(dataset_dir, "valid")

# Step 3: Reorganize into train/val/test folders
base_dir = "./plant_data"
if os.path.exists(base_dir):
    shutil.rmtree(base_dir)
os.makedirs(base_dir)

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(base_dir, split))

# Copy train/valid to our structure
shutil.copytree(train_dir, os.path.join(base_dir, "train"), dirs_exist_ok=True)
shutil.copytree(valid_dir, os.path.join(base_dir, "val"), dirs_exist_ok=True)

# Create test split (10% of training data)
print("🧪 Creating test dataset...")
for class_name in os.listdir(os.path.join(base_dir, "train")):
    class_train_dir = os.path.join(base_dir, "train", class_name)
    class_test_dir = os.path.join(base_dir, "test", class_name)
    os.makedirs(class_test_dir, exist_ok=True)

    images = os.listdir(class_train_dir)
    test_imgs = random.sample(images, int(0.1 * len(images)))

    for img in test_imgs:
        shutil.move(os.path.join(class_train_dir, img), os.path.join(class_test_dir, img))

print("✅ Dataset ready! Folder structure:")
print("""
plant_data/
    train/
        healthy/
        diseased/
    val/
        healthy/
        diseased/
    test/
        healthy/
        diseased/
""")
