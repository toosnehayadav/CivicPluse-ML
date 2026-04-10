import tensorflow as tf
import numpy as np
import os, json
from pathlib import Path
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =========================
# CONFIG
# =========================
DATASET_DIR      = './dataset'
MODEL_SAVE_PATH  = './saved_model/civicpulse_model'
LABELS_PATH      = './saved_model/class_labels.json'

IMG_SIZE         = 224
BATCH_SIZE       = 16

EPOCHS_FROZEN    = 20
EPOCHS_FINETUNE  = 10

LR_FROZEN        = 1e-3
LR_FINETUNE      = 5e-6   # reduced

# =========================
# DATASET
# =========================
DATASET_DIR = Path(DATASET_DIR)

CLASS_NAMES = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(DATASET_DIR / d)
])

NUM_CLASSES = len(CLASS_NAMES)

print("Classes:", CLASS_NAMES)

# =========================
# DATA GENERATORS (STRONG AUGMENTATION)
# =========================
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    validation_split=0.2,
    horizontal_flip=True,
    rotation_range=25,
    brightness_range=[0.7, 1.3],
    zoom_range=0.2,
    shear_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    rescale=1.0/255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    classes=CLASS_NAMES
)

val_gen = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    classes=CLASS_NAMES
)

# Save label map
label_map = {str(v): k for k, v in train_gen.class_indices.items()}
os.makedirs('./saved_model', exist_ok=True)

with open(LABELS_PATH, 'w') as f:
    json.dump(label_map, f, indent=2)

print("Label map saved")

# =========================
# MODEL (REGULARIZED)
# =========================
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)

# Regularized dense layer
x = layers.Dense(
    256,
    activation='relu',
    kernel_regularizer=regularizers.l2(0.001)
)(x)

# Strong dropout
x = layers.Dropout(0.5)(x)

outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR_FROZEN),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

model.summary()

# =========================
# CALLBACKS (FIXED)
# =========================
cb_frozen = [
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        verbose=1
    ),
    callbacks.ModelCheckpoint(
        './saved_model/best_frozen.keras',
        save_best_only=True,
        monitor='val_loss'
    )
]

# =========================
# PHASE 1 TRAINING
# =========================
print("\n=== Phase 1: Training top layers ===")
history_frozen = model.fit(
    train_gen,
    epochs=EPOCHS_FROZEN,
    validation_data=val_gen,
    callbacks=cb_frozen
)

# =========================
# FINE-TUNING
# =========================
base_model.trainable = True

# Unfreeze only top 50 layers (less overfitting)
for layer in base_model.layers[:-50]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR_FINETUNE),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

cb_ft = [
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=2,
        verbose=1
    ),
    callbacks.ModelCheckpoint(
        './saved_model/best_finetuned.keras',
        save_best_only=True,
        monitor='val_loss'
    )
]

# =========================
# PHASE 2 TRAINING
# =========================
print("\n=== Phase 2: Fine-tuning ===")
history_ft = model.fit(
    train_gen,
    epochs=EPOCHS_FINETUNE,
    validation_data=val_gen,
    callbacks=cb_ft
)

# =========================
# SAVE FINAL MODEL
# =========================
model.save(MODEL_SAVE_PATH)

print("\n✅ Model saved at:", MODEL_SAVE_PATH)
print("✅ Labels saved at:", LABELS_PATH)