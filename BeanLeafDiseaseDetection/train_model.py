"""Training script for Bean Leaf Disease Detection.
- Expects dataset folder with train/val/test subfolders (created by dataset_preparation.py)
- Trains a classifier using EfficientNetB0 transfer learning.
- Saves model to trained_model/model_weights.h5
"""
import os
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.optimizers import Adam
import json

DATA_DIR = Path("./dataset")
MODEL_DIR = Path("./trained_model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
IMG_SIZE = (224,224)
BATCH_SIZE = 16
EPOCHS = 30

def get_generators():
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        DATA_DIR/'train',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        DATA_DIR/'val',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    return train_gen, val_gen

def build_model(num_classes):
    # Use EfficientNetB0 with imagenet weights
    base = EfficientNetB0(include_top=False, input_shape=IMG_SIZE + (3,), weights='imagenet')
    
    # Unfreeze all layers for fine-tuning
    for layer in base.layers:
        layer.trainable = True
    
    # Build the model with additional layers
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base.input, outputs=outputs)
    
    # Use a lower learning rate for fine-tuning
    optimizer = Adam(learning_rate=0.00005)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main():
    train_gen, val_gen = get_generators()
    num_classes = len(train_gen.class_indices)
    print('Detected classes:', train_gen.class_indices)
    model = build_model(num_classes)
    
    # Save class indices for prediction mapping
    with open('class_indices.json','w') as f:
        json.dump(train_gen.class_indices, f)
    
    # Create mapping for prevention methods
    class_to_prevention = {
        'angular_leaf_spot': 'Angular_Leaf_Spot',
        'bean_rust': 'Bean_Rust',
        'healthy': 'Healthy'
    }
    
    with open('class_to_prevention.json', 'w') as f:
        json.dump(class_to_prevention, f)
    
    # Callbacks for training
    checkpoint = ModelCheckpoint(
        str(MODEL_DIR/'model_weights.h5'), 
        monitor='val_accuracy', 
        save_best_only=True, 
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.2, 
        patience=3, 
        min_lr=0.000001,
        verbose=1
    )
    early = EarlyStopping(
        monitor='val_loss', 
        patience=10,
        restore_best_weights=True
    )
    
    # Train the model
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[checkpoint, reduce_lr, early]
    )
    
    # Save training history
    history_dict = {
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']]
    }
    
    with open(MODEL_DIR/'training_history.json', 'w') as f:
        json.dump(history_dict, f)
    
    print('Training complete. Model saved to', MODEL_DIR/'model_weights.h5')

if __name__ == '__main__':
    main()
