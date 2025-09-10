import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import random
import glob

# ============================================================
# Step 1: Load class labels from file
# ============================================================
with open("class_labels.txt", "r") as f:
    class_labels = [line.strip() for line in f.readlines()]

print(f"✅ Loaded {len(class_labels)} class labels.")

# ============================================================
# Step 2: Load saved model
# ============================================================
MODEL_PATH = "/Users/anushkagattani/Desktop/Farmer Hacakthon/plant_disease.h5"
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ============================================================
# Step 3: Parameters
# ============================================================
IMG_SIZE = 224

# ============================================================
# Step 4: Prediction function
# ============================================================
def predict_crop(img_path):
    # Load and preprocess image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array, verbose=0)[0]
    class_idx = np.argmax(preds)

    # Map index to class label
    class_name = class_labels[class_idx]
    confidence = float(np.max(preds))

    # Decide health status
    if "healthy" in class_name.lower():
        status = "✅ Your crop is healthy!"
    else:
        status = f"⚠️ Warning! Disease detected: {class_name}"

    return {"crop_name": class_name, "confidence": round(confidence, 3), "status": status}

# ============================================================
# Step 5: Predict on a single image (manually chosen)
# ============================================================
img_path = "/Users/anushkagattani/Desktop/Farmer Hacakthon/data/data/New Plant Diseases Dataset(Augmented)/test/AppleScab2.JPG"
result = predict_crop(img_path)
print("🔍 Prediction on chosen image:", result)

# ============================================================
# Step 6: Predict on a random image from test folder
# ============================================================
test_dir = "/Users/anushkagattani/Desktop/Farmer Hacakthon/data/data/New Plant Diseases Dataset(Augmented)/test"
all_images = glob.glob(test_dir + "/**/*.JPG", recursive=True)  # search inside subfolders
sample_img = random.choice(all_images)
sample_result = predict_crop(sample_img)
print(f"🔍 Random test image: {sample_img}")
print("🔍 Prediction:", sample_result)
