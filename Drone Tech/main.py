import cv2
import pickle
import face_recognition
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from alert_system import send_alert

# ---------------- LOAD MODELS ---------------- #

model = YOLO("models/yolov8n.pt")

tracker = DeepSort(max_age=30)

with open("encodings/face_encodings.pkl", "rb") as f:
    data = pickle.load(f)

video = cv2.VideoCapture(0)

blink_state = False
blink_counter = 0
intruder_detected = False

# Store ID -> Name mapping
track_id_name_map = {}

# ---------------- MAIN LOOP ---------------- #

while True:
    ret, frame = video.read()
    if not ret:
        break

    intruder_detected = False

    results = model(frame)

    detections = []

    # ---------------- YOLO DETECTIONS ---------------- #

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()

        for box, cls, score in zip(boxes, classes, scores):

            if int(cls) == 0:  # Human class

                x1, y1, x2, y2 = map(int, box)

                detections.append(([x1, y1, x2 - x1, y2 - y1], score, 'person'))

    # ---------------- TRACKING ---------------- #

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, w, h = map(int, track.to_ltrb())

        person_roi = frame[t:h, l:w]

        if track_id not in track_id_name_map:

            try:
                rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)

                faces = face_recognition.face_locations(rgb)
                encodings = face_recognition.face_encodings(rgb, faces)

                name = "Unknown"

                for face_encoding in encodings:

                    matches = face_recognition.compare_faces(
                        data["encodings"], face_encoding
                    )

                    if True in matches:
                        idx = matches.index(True)
                        name = data["names"][idx]
                    else:
                        intruder_detected = True
                        send_alert("Unknown Intruder")

                track_id_name_map[track_id] = name

            except:
                track_id_name_map[track_id] = "Unknown"

        name = track_id_name_map[track_id]

        # Draw box
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (l, t), (w, h), color, 2)

        cv2.putText(frame,
                    f"ID {track_id} : {name}",
                    (l, t - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2)

    # ---------------- RED BLINK WARNING ---------------- #

    if intruder_detected:
        blink_counter += 1

        if blink_counter % 20 < 10:
            blink_state = True
        else:
            blink_state = False

        if blink_state:
            H, W, _ = frame.shape

            cv2.rectangle(frame, (0, 0), (W, H), (0, 0, 255), 20)

            cv2.putText(frame,
                        "WARNING: INTRUDER DETECTED",
                        (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (0, 0, 255),
                        3)

    cv2.imshow("Drone Surveillance", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()
