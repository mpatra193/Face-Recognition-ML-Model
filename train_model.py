import os
import pickle
import numpy as np
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --------------------------
# 1) LOAD DATA
# --------------------------
data_dir = os.path.join(os.getcwd(), 'data')

try:
    with open(os.path.join(data_dir, "images.p"), 'rb') as f:
        X = pickle.load(f)

    with open(os.path.join(data_dir, "labels.p"), 'rb') as f:
        y_str = pickle.load(f)
except FileNotFoundError:
    print("Error: Could not find data files. Make sure to run consolidated_data.py first.")
    exit(1)

# --------------------------
# 2) PREPROCESS DATA
# --------------------------
# Reshape X for CNN (N, 100, 100, 1) and normalize pixel values to [0, 1]
X = X.reshape(-1, 100, 100, 1) / 255.0

# Encode string labels (e.g., 'prasad') into integers (e.g., 0, 1, 2)
le = LabelEncoder()
y_int = le.fit_transform(y_str)

# Convert integer labels to one-hot encoding
y = to_categorical(y_int)

# Save the label mapping so recognize.py can read the predicted names
label_mapping = {index: label for index, label in enumerate(le.classes_)}
with open(os.path.join(data_dir, "label_map.p"), 'wb') as f:
    pickle.dump(label_mapping, f)
print(f"Saved label mapping: {label_mapping}")

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --------------------------
# 3) BUILD MODEL
# --------------------------
num_classes = len(le.classes_)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 1)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --------------------------
# 4) TRAIN MODEL
# --------------------------
print("Training model...")
model.fit(X_train, y_train, epochs=10, batch_size=16, validation_data=(X_test, y_test))

# --------------------------
# 5) SAVE MODEL
# --------------------------
model.save("final_model.h5")
print("Model trained and saved to 'final_model.h5'. You can now use recognize.py!")
