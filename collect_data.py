import cv2                      # OpenCV for image and video processing
import urllib                  # To read image from an online URL
import numpy as np             # For array operations

# Load the Haarcascade face detection model
# This file helps OpenCV identify human faces in an image
classifier = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

# Start the laptop webcam (0 is usually the default built-in webcam)
cam = cv2.VideoCapture(0)

# List to store the 100 captured face images
data = []

# Loop until 100 face images are collected
while len(data) < 100:

    # Read a frame from the laptop webcam
    ret, frame = cam.read()
    if not ret:
        print("Failed to grab frame from webcam")
        break

    # Detect faces (returns x, y, width, height)
    face_points = classifier.detectMultiScale(frame, 1.3, 5)

    # If at least one face is detected
    if len(face_points) > 0:
        for x, y, w, h in face_points:

            # Crop the detected face
            face_frame = frame[y:y+h+1, x:x+w+1]

            # Show only the face
            cv2.imshow("Only face", face_frame)

            # Add face to data list if count is less than 100
            if len(data) <= 100:
                print(len(data) + 1, "/100")
                data.append(face_frame)
                break   # capture only one face per frame

    # Display count on main frame
    cv2.putText(frame, "Captured: " + str(len(data)) + "/100", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "Press 'q' to exit early", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Show the full frame with count
    cv2.imshow("frame", frame)

    # Quit if 'q' is pressed
    if cv2.waitKey(30) == ord("q"):
        break

# Release the webcam and close all OpenCV windows
cam.release()
cv2.destroyAllWindows()

# If exactly 100 samples collected
if len(data) == 100:
    name = input("Enter Face holder name: ")

    # Make sure images directory exists
    import os
    os.makedirs("images", exist_ok=True)

    # Save each of the 100 face images to folder
    for i in range(100):
        cv2.imwrite("images/" + name + "_" + str(i) + ".jpg", data[i])

    print("Done")
else:
    print("Need more data")
