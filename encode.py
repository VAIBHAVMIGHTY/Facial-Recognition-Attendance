import os
import pickle
# pyrefly: ignore [missing-import]
from deepface import DeepFace

def encode_faces():
    dataset_dir = "dataset"
    encodings_file = "encodings.pickle"
    
    known_encodings = []
    known_names = []

    print("Extracting CNN features...")
    
    for root, dirs, files in os.walk(dataset_dir):
        for file in files:
            if file.endswith(('jpg', 'jpeg', 'png')):
                img_path = os.path.join(root, file)
                name = os.path.basename(root)
                
                print(f"Processing {img_path} for {name}")
                
                try:
                    # We use DeepFace to extract the 128D/512D embedding.
                    # enforce_detection=False since we already cropped faces using Haar Cascade
                    embedding_objs = DeepFace.represent(img_path=img_path, model_name="Facenet", enforce_detection=False)
                    if embedding_objs:
                        # Extract the embedding list and append
                        embedding = embedding_objs[0]["embedding"]
                        known_encodings.append(embedding)
                        known_names.append(name)
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")

    data = {"encodings": known_encodings, "names": known_names}
    with open(encodings_file, "wb") as f:
        pickle.dump(data, f)
        
    print(f"Successfully encoded {len(known_names)} faces and saved to {encodings_file}.")

if __name__ == "__main__":
    encode_faces()
