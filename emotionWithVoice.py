import cv2
import numpy as np
import pyttsx3
import time
from tensorflow.keras.models import load_model

# ==============================
# SPEAK FUNCTION (RESET ENGINE)
# ==============================
def speak(text, voice_index=0):
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')

    if voice_index < len(voices):
        engine.setProperty('voice', voices[voice_index].id)

    engine.setProperty('rate', 160)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

# ==============================
# LOAD MODEL
# ==============================
model = load_model("emotion_model.h5", compile=False)
print("Emotion model loaded successfully!")

# ==============================
# EMOTIONS
# ==============================
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Emotion → Voice index
EMOTION_VOICE_INDEX = {
    "Happy": 1,
    "Sad": 0,
    "Angry": 0,
    "Fear": 1,
    "Surprise": 1,
    "Disgust": 0,
    "Neutral": 0
}

# ==============================
# FACE DETECTOR
# ==============================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ==============================
# WEBCAM
# ==============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("ERROR: Webcam not detected")
    exit()

print("Emotion Detection Started | Press Q to Exit")

# ==============================
# VARIABLES
# ==============================
previous_emotion = ""
last_speak_time = 0
speak_delay = 1.2  # seconds

# ==============================
# MAIN LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))
        face = face.astype("float32") / 255.0
        face = np.reshape(face, (1, 64, 64, 1))

        preds = model.predict(face, verbose=0)[0]
        emotion = EMOTIONS[np.argmax(preds)]

        print("Detected:", emotion)

        # SPEAK EVERY TIME EMOTION CHANGES
        if emotion != previous_emotion:
            if time.time() - last_speak_time > speak_delay:
                voice_idx = EMOTION_VOICE_INDEX.get(emotion, 0)
                speak(f"You look {emotion.lower()}", voice_idx)
                previous_emotion = emotion
                last_speak_time = time.time()

        # DRAW
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
        break

    cv2.imshow("Emotion Detection with Voice", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
