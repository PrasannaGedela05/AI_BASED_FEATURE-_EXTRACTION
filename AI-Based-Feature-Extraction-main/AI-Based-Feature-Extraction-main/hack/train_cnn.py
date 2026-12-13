import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

print("🚀 Starting True CNN Training (Phase 2: Fine-Tuning) in hack workspace...")

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "iith", "final_dataset1.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "iith", "dataset", "images")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "hack", "mobilenet_model_finetuned.h5")

# 1. Load Data
df = pd.read_csv(CSV_PATH)
labels_cols = ["building", "road", "vegetation", "water", "soil", "background"]

filepaths = []
valid_indices = []

for idx, row in df.iterrows():
    fpath = os.path.join(IMAGES_DIR, row["filename"])
    if os.path.exists(fpath):
        filepaths.append(fpath)
        valid_indices.append(idx)

df = df.iloc[valid_indices]
y = df[labels_cols].values

print(f"✅ Found {len(filepaths)} valid images for training.")

# 2. Split Data
train_paths, val_paths, y_train, y_val = train_test_split(filepaths, y, test_size=0.15, random_state=42)

# 3. Create tf.data pipeline
def parse_function(filename, label):
    image_string = tf.io.read_file(filename)
    image = tf.image.decode_png(image_string, channels=3)
    image = tf.image.resize(image, [256, 256])
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label

BATCH_SIZE = 32

train_ds = tf.data.Dataset.from_tensor_slices((train_paths, y_train))
train_ds = train_ds.shuffle(buffer_size=1000).map(parse_function, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((val_paths, y_val))
val_ds = val_ds.map(parse_function, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# Data Augmentation Layer (runs on GPU during training)
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip("horizontal_and_vertical"),
  tf.keras.layers.RandomRotation(0.2),
  tf.keras.layers.RandomZoom(0.2),
])

# 4. Build Model
print("🏗️ Building MobileNetV2 Architecture with Augmentation...")
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(256, 256, 3),
    include_top=False,
    weights='imagenet'
)
# Freeze the base initially
base_model.trainable = False

inputs = tf.keras.Input(shape=(256, 256, 3))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(256, activation='relu')(x)
x = tf.keras.layers.Dropout(0.4)(x)
x = tf.keras.layers.Dense(128, activation='relu')(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(6, activation='sigmoid')(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 5. Train Top Layers First
print("🏋️ Training Top Layers...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=12
)

# 6. Fine-Tuning Phase (Unfreeze top of base model)
print("🔥 Unfreezing Top Layers of Base Model for Fine-Tuning...")
base_model.trainable = True

# Fine-tune from this layer onwards
fine_tune_at = 100

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    loss='binary_crossentropy',
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), # Much smaller learning rate
    metrics=['accuracy']
)

early_stop_ft = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30, # Longer training needed for fine-tuning
    callbacks=[early_stop_ft]
)

# 7. Save Model
model.save(MODEL_SAVE_PATH)
print(f"🎯 Fine-tuned model saved successfully to: {MODEL_SAVE_PATH}")
