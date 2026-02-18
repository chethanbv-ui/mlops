# Install tensorflow (Colab usually has it, but safe to ensure)
!pip install tensorflow -q

# Import required libraries
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Dataset
X = np.array([[30],[40],[50],[60],[20],[10],[70]])
y = np.array([0,1,1,1,0,0,1])

# Build model
model = Sequential()
model.add(Dense(250, activation='relu', input_dim=1))
model.add(Dense(100, activation='relu'))
model.add(Dense(50, activation='relu'))
model.add(Dense(25, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# Compile
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train
model.fit(X, y, epochs=100, verbose=1)

# Predict
X_marks = np.array([[20]])
prediction = model.predict(X_marks)

print("Raw Prediction:", prediction)

# Convert to class (0 or 1)
if prediction[0][0] > 0.5:
    print("Predicted Class: 1")
else:
    print("Predicted Class: 0")