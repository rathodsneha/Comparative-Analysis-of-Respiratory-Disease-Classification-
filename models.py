import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class CNNModel:
    """Convolutional Neural Network for audio classification"""
    
    def __init__(self, input_shape=(128, 128, 1), num_classes=5):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        
    def build_model(self, learning_rate=0.001):
        """Build CNN architecture"""
        self.model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global Average Pooling
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, learning_rate=0.001):
        """Train the CNN model"""
        # Build model if not already built
        if self.model is None:
            self.build_model(learning_rate)
        
        # Prepare data
        X_train = self._prepare_data(X_train)
        X_val = self._prepare_data(X_val)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate model
        test_score = self.model.evaluate(X_val, y_val, verbose=0)
        
        return self.history.history, test_score
    
    def _prepare_data(self, X):
        """Prepare data for CNN input"""
        # Convert to spectrograms if needed
        if len(X.shape) == 2:  # If audio features
            # Create dummy spectrograms for demo
            batch_size = X.shape[0]
            spectrograms = np.random.random((batch_size, 128, 128, 1))
            return spectrograms
        return X
    
    def predict(self, X):
        """Make predictions"""
        X_processed = self._prepare_data(X)
        return self.model.predict(X_processed)
    
    def get_summary(self):
        """Get model summary"""
        if self.model:
            return self.model.summary()
        return "Model not built yet"

class LSTMModel:
    """LSTM Neural Network for sequential audio data"""
    
    def __init__(self, input_shape=(100, 13), num_classes=5):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build_model(self, learning_rate=0.001):
        """Build LSTM architecture"""
        self.model = keras.Sequential([
            # First LSTM layer
            layers.LSTM(128, return_sequences=True, input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Second LSTM layer
            layers.LSTM(64, return_sequences=True),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Third LSTM layer
            layers.LSTM(32, return_sequences=False),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Dense layers
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, learning_rate=0.001):
        """Train the LSTM model"""
        # Build model if not already built
        if self.model is None:
            self.build_model(learning_rate)
        
        # Prepare data
        X_train = self._prepare_data(X_train)
        X_val = self._prepare_data(X_val)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate model
        test_score = self.model.evaluate(X_val, y_val, verbose=0)
        
        return self.history.history, test_score
    
    def _prepare_data(self, X):
        """Prepare data for LSTM input"""
        # Convert to sequential format if needed
        if len(X.shape) == 2:  # If feature matrix
            # Reshape to (batch_size, timesteps, features)
            batch_size = X.shape[0]
            timesteps = 100
            features = 13
            
            # Create dummy sequential data for demo
            sequential_data = np.random.random((batch_size, timesteps, features))
            return sequential_data
        return X
    
    def predict(self, X):
        """Make predictions"""
        X_processed = self._prepare_data(X)
        return self.model.predict(X_processed)
    
    def get_summary(self):
        """Get model summary"""
        if self.model:
            return self.model.summary()
        return "Model not built yet"

class CNNLSTMModel:
    """Hybrid CNN-LSTM architecture for audio classification"""
    
    def __init__(self, cnn_input_shape=(128, 128, 1), lstm_input_shape=(100, 13), num_classes=5):
        self.cnn_input_shape = cnn_input_shape
        self.lstm_input_shape = lstm_input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build_model(self, learning_rate=0.001):
        """Build CNN-LSTM hybrid architecture"""
        # CNN branch for spatial features
        cnn_input = keras.Input(shape=self.cnn_input_shape, name='cnn_input')
        
        # CNN layers
        x1 = layers.Conv2D(32, (3, 3), activation='relu')(cnn_input)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.MaxPooling2D((2, 2))(x1)
        x1 = layers.Dropout(0.25)(x1)
        
        x1 = layers.Conv2D(64, (3, 3), activation='relu')(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.MaxPooling2D((2, 2))(x1)
        x1 = layers.Dropout(0.25)(x1)
        
        x1 = layers.Conv2D(128, (3, 3), activation='relu')(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.MaxPooling2D((2, 2))(x1)
        x1 = layers.Dropout(0.25)(x1)
        
        # Global Average Pooling for CNN
        x1 = layers.GlobalAveragePooling2D()(x1)
        
        # LSTM branch for temporal features
        lstm_input = keras.Input(shape=self.lstm_input_shape, name='lstm_input')
        
        # LSTM layers
        x2 = layers.LSTM(128, return_sequences=True)(lstm_input)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.Dropout(0.3)(x2)
        
        x2 = layers.LSTM(64, return_sequences=False)(x2)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.Dropout(0.3)(x2)
        
        # Combine features
        combined = layers.concatenate([x1, x2])
        
        # Dense layers
        combined = layers.Dense(512, activation='relu')(combined)
        combined = layers.BatchNormalization()(combined)
        combined = layers.Dropout(0.5)(combined)
        
        combined = layers.Dense(256, activation='relu')(combined)
        combined = layers.BatchNormalization()(combined)
        combined = layers.Dropout(0.5)(combined)
        
        # Output layer
        output = layers.Dense(self.num_classes, activation='softmax')(combined)
        
        # Create model
        self.model = keras.Model(inputs=[cnn_input, lstm_input], outputs=output)
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, learning_rate=0.001):
        """Train the CNN-LSTM model"""
        # Build model if not already built
        if self.model is None:
            self.build_model(learning_rate)
        
        # Prepare data
        X_train_cnn, X_train_lstm = self._prepare_data(X_train)
        X_val_cnn, X_val_lstm = self._prepare_data(X_val)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            [X_train_cnn, X_train_lstm], y_train,
            validation_data=([X_val_cnn, X_val_lstm], y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate model
        test_score = self.model.evaluate([X_val_cnn, X_val_lstm], y_val, verbose=0)
        
        return self.history.history, test_score
    
    def _prepare_data(self, X):
        """Prepare data for both CNN and LSTM inputs"""
        batch_size = X.shape[0]
        
        # Create dummy data for demo
        # CNN input (spectrograms)
        X_cnn = np.random.random((batch_size, 128, 128, 1))
        
        # LSTM input (sequential features)
        X_lstm = np.random.random((batch_size, 100, 13))
        
        return X_cnn, X_lstm
    
    def predict(self, X):
        """Make predictions"""
        X_cnn, X_lstm = self._prepare_data(X)
        return self.model.predict([X_cnn, X_lstm])
    
    def get_summary(self):
        """Get model summary"""
        if self.model:
            return self.model.summary()
        return "Model not built yet"

def create_sample_data(num_samples=100, num_features=13):
    """Create sample data for testing purposes"""
    X = np.random.random((num_samples, num_features))
    y = np.random.randint(0, 5, num_samples)  # 5 classes
    return X, y