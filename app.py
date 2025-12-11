import cv2
import streamlit as st
import numpy as np

# Use OpenCV's built-in cascade (recommended)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# OR use your downloaded file with raw string:
# face_cascade = cv2.CascadeClassifier(r"C:\Users\USER\Downloads\haarcascade_frontalface_default.xml")

def detect_faces():
    cap = cv2.VideoCapture(0)
    stframe = st.empty()
    stop_button = st.button("Stop Detection")
    
    while cap.isOpened() and not stop_button:
        ret, frame = cap.read()
        
        if not ret:
            st.error("Failed to access webcam")
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame_rgb, channels="RGB", caption=f"Detected {len(faces)} face(s)")
    
    cap.release()

def app():
    st.title("Face Detection using Viola-Jones Algorithm")
    st.write("Press the button below to start detecting faces from your webcam")
    
    if st.button("Start Detection"):
        detect_faces()

if __name__ == "__main__":
    app()
