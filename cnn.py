import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import numpy as np
from tensorflow.keras.preprocessing import image
import random

# ============================================================
# Step 1: Paths (already downloaded/unzipped from Kaggle)
# ============================================================
DATA_DIR = "/Users/anushkagattani/Desktop/Farmer Hacakthon/data/data/New Plant Diseases Dataset(Augmented)"   # <-- Change path if needed
WEIGHTS_PATH = "/Users/anushkagattani/Desktop/Farmer Hacakthon/weights/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top (1).h5"  # <-- Change if needed

train_dir = os.path.join(DATA_DIR, "train")
val_dir   = os.path.join(DATA_DIR, "valid")
test_dir  = os.path.join(DATA_DIR, "test")   # contains images directly

# ============================================================
# Step 2: Data Generators
# ============================================================
IMG_SIZE = 224
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    shear_range=0.2,
    fill_mode="nearest"
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)
val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# ⚠️ Test folder has no subfolders
test_gen = val_datagen.flow_from_directory(
    directory=os.path.dirname(test_dir),   # parent folder
    classes=[os.path.basename(test_dir)],  # treat "test" as one class
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode=None,   # unlabeled
    shuffle=False
)

# ============================================================
# Step 3: Build Model (MobileNetV2 Transfer Learning)
# ============================================================
# Create the base model without weights
base_model = MobileNetV2(weights=None, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))

# Load the weights from local file
base_model.load_weights(WEIGHTS_PATH)

# Freeze base model initially
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
preds = Dense(train_gen.num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=preds)

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

print("🚀 Training model...")
history = model.fit(train_gen, validation_data=val_gen, epochs=10)

# Fine-tuning: unfreeze last 30 layers
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
    
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
print("🔧 Fine-tuning...")
history_finetune = model.fit(train_gen, validation_data=val_gen, epochs=5)

# ============================================================
# Step 4: Save Model + Convert to TFLite
# ============================================================
model.save("plant_disease.h5")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open("plant_disease.tflite", "wb") as f:
    f.write(tflite_model)

print("🎉 Model saved as plant_disease.h5 & plant_disease.tflite")

# ============================================================
# Step 5: Prediction Function
# ============================================================
def predict_crop(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)[0]
    class_idx = np.argmax(preds)
    class_name = list(train_gen.class_indices.keys())[class_idx]
    health_score = float(np.max(preds))  # confidence

    return {"crop_name": class_name, "health_score": round(health_score, 3)}

# Example: predict on a random image from test folder
sample_img = random.choice(os.listdir(test_dir))
print("🔍 Sample Prediction:", predict_crop(os.path.join(test_dir, sample_img)))

# ============================================================
# Step 6: Predict all test images
# ============================================================
predictions = model.predict(test_gen)
predicted_classes = np.argmax(predictions, axis=1)

class_labels = list(train_gen.class_indices.keys())

for i, fname in enumerate(test_gen.filenames):
    print(f"{fname} → {class_labels[predicted_classes[i]]} "
          f"(confidence {np.max(predictions[i]):.3f})")
