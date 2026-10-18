import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

# Load trained model
model = load_model("Final_EfficientNetB0.keras")

# Class Labels
labels = ["Clear Skin", "Dark Spots", "Puffy Eyes", "Wrinkles"]

# Load Haar Cascade for Face Detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect Faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Draw bounding box 🟩
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Crop & preprocess face
        face_roi = frame[y:y+h, x:x+w]
        face_resized = cv2.resize(face_roi, (224, 224))
        face_input = preprocess_input(face_resized.astype(np.float32))
        face_input = np.expand_dims(face_input, axis=0)

        # Model Prediction
        preds = model.predict(face_input)[0]
        top_idx = np.argsort(preds)[::-1]  # Sort highest → lowest

        best_label = labels[top_idx[0]]
        best_conf = preds[top_idx[0]] * 100

        # Top-3 text
        top3_text = ", ".join([f"{labels[i]} {preds[i]*100:.1f}%" for i in top_idx[:3]])

        # Show highest result above face
        cv2.putText(frame, f"{best_label}: {best_conf:.1f}%",
                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        # Optional confidence warning
        if best_conf < 50:
            cv2.putText(frame, "Low Confidence!",
                        (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

        # Show Top-3 below the bounding box
        cv2.putText(frame, f"Top3: {top3_text}",
                    (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1)

    cv2.imshow("Skin Condition Prediction - Multi Face", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()