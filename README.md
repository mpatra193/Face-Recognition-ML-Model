# Face Recognition ML Model

This repository contains a complete pipeline for real-time face recognition using OpenCV and a Convolutional Neural Network (CNN) built with Keras/TensorFlow.

## Project Structure

- `collect_data.py`: Script to capture face images using your webcam.
- `consolidated_data.py`: Script to preprocess, resize, and store collected images into a usable format (`.p` pickle files).
- `train_model.py`: Script to train a CNN on the preprocessed image data.
- `eval_accuracy.py`: Script to evaluate the test accuracy of the trained model.
- `recognize.py`: Script to perform real-time face recognition using the webcam and the trained model.
- `haarcascade_frontalface_default.xml`: Haar Cascade model used for initial face detection.
- `requirements.txt`: List of dependencies required to run the scripts.

## Setup & Requirements

1. Ensure you have Python 3.x installed.
2. Install the required dependencies using pip:
   ```bash
   pip install -r requirements.txt
   ```

## Usage Workflow

### 1. Collect Data
Run the data collection script to capture 100 images of a face. You will be prompted to enter the name of the person.
```bash
python collect_data.py
```
*Press `q` to exit early if needed.*

### 2. Consolidate and Preprocess Data
Run the consolidation script to resize images, convert them to grayscale, and save them into the `data/` directory.
```bash
python consolidated_data.py
```

### 3. Train the Model
Train the CNN model. This script splits the data, builds a neural network, trains it, and saves the final model as `final_model.h5`.
```bash
python train_model.py
```

### 4. Evaluate Accuracy
*(Optional)* Check how well the model performs on the test data split.
```bash
python eval_accuracy.py
```

### 5. Real-Time Face Recognition
Run the recognition script to test the model using your webcam. The script will draw a bounding box around detected faces and display the predicted name.
```bash
python recognize.py
```
*Press `q` to exit the webcam feed.*
