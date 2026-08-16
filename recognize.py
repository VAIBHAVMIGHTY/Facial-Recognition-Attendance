import cv2  # pyrefly: ignore [missing-import]
import pickle
import numpy as np
import pandas as pd  # pyrefly: ignore [missing-import]
from datetime import datetime
import os
from deepface import DeepFace  # pyrefly: ignore [missing-import]

def get_cosine_distance(a, b):
    a = np.array(a)
    b = np.array(b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 1.0
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def mark_attendance(name):
    attendance_dir = "attendance"
    os.makedirs(attendance_dir, exist_ok=True)
    
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    
    file_path = os.path.join(attendance_dir, f"Attendance_{date_str}.csv")
    
    if not os.path.isfile(file_path):
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_csv(file_path, index=False)
        
    df = pd.read_csv(file_path)
    
    if name not in df["Name"].values:
        new_row = {"Name": name, "Date": date_str, "Time": time_str}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(file_path, index=False)
        print(f"Attendance marked for {name} at {time_str}")
        return True
    return False

def recognize():
    encodings_file = "encodings.pickle"
    if not os.path.exists(encodings_file):
        print("Encodings file not found. Please run encode.py first.")
        return

    print("Loading encodings...")
    with open(encodings_file, "rb") as f:
        data = pickle.load(f)
        
    known_encodings = data["encodings"]
    known_names = data["names"]
    
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    
    print("Starting webcam... Press 'q' to quit.")
    
    # Threshold for Facenet is around 0.40
    threshold = 0.40

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        
        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            name = "Unknown"
            
            try:
                # Get CNN embedding
                embedding_objs = DeepFace.represent(img_path=face_img, model_name="Facenet", enforce_detection=False)
                if embedding_objs:
                    face_embedding = embedding_objs[0]["embedding"]
                    
                    # Compare with known encodings
                    distances = [get_cosine_distance(face_embedding, known_emb) for known_emb in known_encodings]
                    
                    if distances:
                        min_dist_idx = np.argmin(distances)
                        min_dist = distances[min_dist_idx]
                        
                        if min_dist <= threshold:
                            name = known_names[min_dist_idx]
                            mark_attendance(name)
            except Exception:
                pass
                
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            
        cv2.imshow('Face Recognition Attendance', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize()
