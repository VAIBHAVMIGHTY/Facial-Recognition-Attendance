import cv2  # pyrefly: ignore [missing-import]
import os

def register_student():
    name = input("Enter student name: ").strip()
    if not name:
        print("Name cannot be empty!")
        return

    save_dir = os.path.join("dataset", name)
    os.makedirs(save_dir, exist_ok=True)

    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)

    count = 0
    print("Press 's' to save a face image. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

        display_frame = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(display_frame, "Face Detected", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        cv2.imshow('Registration', display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            if len(faces) == 1:
                (x, y, w, h) = faces[0]
                # Save the face ROI
                face_img = frame[y:y+h, x:x+w]
                img_path = os.path.join(save_dir, f"{name}_{count}.jpg")
                cv2.imwrite(img_path, face_img)
                print(f"Saved {img_path}")
                count += 1
            elif len(faces) == 0:
                print("No face detected! Please look at the camera.")
            else:
                print("Multiple faces detected! Please ensure only one face is in the frame.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Registration complete. {count} images saved for {name}.")

if __name__ == "__main__":
    register_student()
