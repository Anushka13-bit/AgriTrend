import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Path to your training dataset (the same you used when training the model)
DATA_DIR = "/Users/anushkagattani/Desktop/Farmer Hacakthon/data/data/New Plant Diseases Dataset(Augmented)/train"

# Create a data generator just to read classes (no need to train again)
datagen = ImageDataGenerator(rescale=1./255)

generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical"
)

# Get class indices (dict: {"class_name": index})
class_indices = generator.class_indices
print("Class indices mapping:", class_indices)

# Convert dict to a sorted list (index order)
class_labels = list(class_indices.keys())
print("\n✅ Class labels in correct order:")
for i, label in enumerate(class_labels):
    print(i, ":", label)

# (Optional) Save to file for later use
with open("class_labels.txt", "w") as f:
    for label in class_labels:
        f.write(label + "\n")
