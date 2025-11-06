import streamlit as st
import cv2
from tensorflow.keras.models import load_model
import numpy as np

# Load the emotion detection model
model = load_model("models/emotion_model.h5")

# Emotion categories
labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

st.title("😊 Real-Time Emotion Detector using AI")
st.write("Turn on your webcam and see your emotion in real-time!")

# Checkbox for camera
run = st.checkbox("Start Camera")

# Image window
FRAME_WINDOW = st.image([])
camera = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while run:
    ret, frame = camera.read()
    if not ret:
        st.warning("⚠️ Camera not detected. Please check webcam connection.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = cv2.equalizeHist(face)
        face = face / 255.0
        face = np.expand_dims(face, axis=-1)  # Add grayscale channel
        face = np.expand_dims(face, axis=0)   # Add batch dimension

        preds = model.predict(face)
        emotion = labels[np.argmax(preds)]

        # Rectangle + label on video
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2)

    FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

camera.release()
st.success("✅ Camera stopped successfully.")
