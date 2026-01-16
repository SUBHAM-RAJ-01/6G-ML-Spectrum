"""
CNN Model Architecture for Spectrum Classification
Implements deep learning models for classifying RF signals from spectrograms.
"""

import numpy as np
from typing import Tuple, Optional
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model


def create_spectrum_cnn(input_shape: Tuple[int, int, int], 
                        num_classes: int,
                        dropout_rate: float = 0.5) -> Model:
    """
    Create CNN model for spectrum classification.
    
    Args:
        input_shape: Shape of input spectrograms (height, width, channels)
        num_classes: Number of output classes
        dropout_rate: Dropout rate for regularization
    
    Returns:
        Compiled Keras model
    """
    inputs = keras.Input(shape=input_shape)
    
    # First convolutional block
    x = layers.Conv2D(32, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Second convolutional block
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Third convolutional block
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Dense layers
    x = layers.Flatten()(x)
    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs, name='SpectrumCNN')
    
    return model


def create_residual_cnn(input_shape: Tuple[int, int, int],
                        num_classes: int) -> Model:
    """
    Create ResNet-style CNN for spectrum classification.
    
    Args:
        input_shape: Shape of input spectrograms
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    def residual_block(x, filters, kernel_size=3, stride=1):
        shortcut = x
        
        x = layers.Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        x = layers.Conv2D(filters, kernel_size, padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        if stride != 1 or shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same')(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)
        
        x = layers.Add()([x, shortcut])
        x = layers.Activation('relu')(x)
        return x
    
    inputs = keras.Input(shape=input_shape)
    
    # Initial convolution
    x = layers.Conv2D(32, (7, 7), strides=2, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=2, padding='same')(x)
    
    # Residual blocks
    x = residual_block(x, 32)
    x = residual_block(x, 32)
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 64)
    x = residual_block(x, 128, stride=2)
    x = residual_block(x, 128)
    
    # Global pooling and output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs, name='ResidualSpectrumCNN')
    
    return model


def create_lightweight_cnn(input_shape: Tuple[int, int, int],
                           num_classes: int) -> Model:
    """
    Create lightweight CNN for faster training and inference.
    
    Args:
        input_shape: Shape of input spectrograms
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    inputs = keras.Input(shape=input_shape)
    
    x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs, name='LightweightSpectrumCNN')
    
    return model


def compile_model(model: Model, 
                  learning_rate: float = 0.001,
                  optimizer: str = 'adam') -> Model:
    """
    Compile model with optimizer and loss function.
    
    Args:
        model: Keras model
        learning_rate: Learning rate
        optimizer: Optimizer name ('adam', 'sgd', 'rmsprop')
    
    Returns:
        Compiled model
    """
    if optimizer == 'adam':
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer == 'sgd':
        opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    elif optimizer == 'rmsprop':
        opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=opt,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_callbacks(model_path: str = 'models/best_model.keras',
                  patience: int = 10) -> list:
    """
    Get training callbacks.
    
    Args:
        model_path: Path to save best model
        patience: Early stopping patience
    
    Returns:
        List of callbacks
    """
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    return callbacks


class SpectrumClassifier:
    """High-level interface for spectrum classification."""
    
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int,
                 model_type: str = 'standard'):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_type = model_type
        self.model = None
        self.history = None
        
        self._build_model()
    
    def _build_model(self):
        """Build the CNN model."""
        if self.model_type == 'standard':
            self.model = create_spectrum_cnn(self.input_shape, self.num_classes)
        elif self.model_type == 'residual':
            self.model = create_residual_cnn(self.input_shape, self.num_classes)
        elif self.model_type == 'lightweight':
            self.model = create_lightweight_cnn(self.input_shape, self.num_classes)
        else:
            self.model = create_spectrum_cnn(self.input_shape, self.num_classes)
        
        self.model = compile_model(self.model)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 50, batch_size: int = 32,
              model_save_path: str = 'models/best_model.keras') -> dict:
        """Train the model."""
        callbacks = get_callbacks(model_save_path)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        return np.argmax(self.model.predict(X), axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self.model.predict(X)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """Evaluate model on test data."""
        return self.model.evaluate(X, y, verbose=0)
    
    def save(self, path: str):
        """Save model to file."""
        self.model.save(path)
    
    def load(self, path: str):
        """Load model from file."""
        self.model = keras.models.load_model(path)
    
    def summary(self):
        """Print model summary."""
        self.model.summary()
