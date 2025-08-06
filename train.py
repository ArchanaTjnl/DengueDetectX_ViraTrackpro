import pandas as pd
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
from preprocessing import load_and_preprocess_data
from model import build_model
import numpy as np

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess_data('data.csv')

# Reshape for LSTM: (samples, timesteps, features)
X_train = np.expand_dims(X_train, axis=1)
X_test = np.expand_dims(X_test, axis=1)

# Build and train model
model = build_model((X_train.shape[1], X_train.shape[2]))
model.fit(X_train, y_train, epochs=20, validation_split=0.2, batch_size=32)

# Evaluate model
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
print(classification_report(y_test, y_pred_classes))
print(confusion_matrix(y_test, y_pred_classes))