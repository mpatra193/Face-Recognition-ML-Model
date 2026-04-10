
import urllib
import cv2
import numpy as np
from keras.models import load_model

classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

model = load_model("final_model.h5")

# Start the laptop webcam
cam = cv2.VideoCapture(0)

import pickle
import os

def get_pred_label(pred):
    data_dir = os.path.join(os.getcwd(), 'data')
    label_map_path = os.path.join(data_dir, "label_map.p")
    
    if os.path.exists(label_map_path):
        with open(label_map_path, 'rb') as f:
            label_map = pickle.load(f)
        return label_map.get(pred, "Unknown")
    else:
        # Fallback to hardcoded if label_map doesn't exist yet
        labels = ['monalisha', 'nirmal sir', 'satyabrata', 'smarika']
        if pred < len(labels):
            return labels[pred]
        return "Unknown"

def preprocess(img):
    img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img,(100,100))
    img = cv2.equalizeHist(img)
    img = img.reshape(1,100,100,1)
    img = img/255
    return img
    


while True:
    
    ret, frame = cam.read()
    if not ret:
        break
    
    faces = classifier.detectMultiScale(frame,1.5,5)
      
    for x,y,w,h in faces:
        face = frame[y:y+h,x:x+w]
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),5)
        cv2.putText(frame,get_pred_label(np.argmax(model.predict(preprocess(face)))),
                    (200,200),cv2.FONT_HERSHEY_COMPLEX,1,
                    (255,0,0),2)
        
    # Show instructions on screen
    cv2.putText(frame, "Press 'q' to exit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow("capture",frame)
    if cv2.waitKey(1)==ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

