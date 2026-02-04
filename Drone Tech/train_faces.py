import face_recognition
import os
import pickle
import cv2

dataset_path = "dataset/soldiers"

known_encodings = []
known_names = []

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        image = face_recognition.load_image_file(img_path)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_encodings.append(encodings[0])
            known_names.append(person)

print("[INFO] Saving encodings...")

data = {"encodings": known_encodings, "names": known_names}

with open("encodings/face_encodings.pkl", "wb") as f:
    pickle.dump(data, f)

print("[INFO] Training Completed")
