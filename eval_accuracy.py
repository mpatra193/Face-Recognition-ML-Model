import os, pickle
import numpy as np
import tensorflow as tf
from keras.models import load_model
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

data_dir = os.path.join(os.getcwd(), 'data')
with open(os.path.join(data_dir, "images.p"), 'rb') as f: X = pickle.load(f)
with open(os.path.join(data_dir, "labels.p"), 'rb') as f: y_str = pickle.load(f)

X = X.reshape(-1, 100, 100, 1) / 255.0
le = LabelEncoder()
y_int = le.fit_transform(y_str)
y = to_categorical(y_int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = load_model("final_model.h5")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
