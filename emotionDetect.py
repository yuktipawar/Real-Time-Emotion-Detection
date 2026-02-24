import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ==============================
# LOAD MODEL
# ==============================
MODEL_PATH = "emotion_model.h5"

model = load_model(MODEL_PATH, compile=False)
model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

print("Emotion model loaded successfully!")

# ==============================
# EMOTIONS
# ==============================
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# ==============================
# FACE DETECTOR
# ==============================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade..xml"
)

# ==============================
# WEBCAM (FIXED)
# ==============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Webcam not detected!")
    exit()

print("Emotion Detection Started... Press Q to exit")

# ==============================
# LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame from webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))
        face = face.astype("float32") / 255.0
        face = np.reshape(face, (1, 64, 64, 1))

        preds = model.predict(face, verbose=0)
        emotion = EMOTIONS[np.argmax(preds)]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
