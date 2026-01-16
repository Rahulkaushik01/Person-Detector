import cv2
import os
import pandas as pd
from ultralytics import YOLO


WARMUP_SECONDS = 4
FACE_CONFIDENCE = 0.5


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "video", "class2.mp4")

FACE_PROTO = os.path.join(BASE_DIR, "models", "deploy.prototxt.txt")
FACE_MODEL = os.path.join(BASE_DIR, "models", "res10_300x300_ssd_iter_140000.caffemodel")

person_model = YOLO("yolov8n.pt")
face_net = cv2.dnn.readNetFromCaffe(FACE_PROTO, FACE_MODEL)


cap = cv2.VideoCapture(VIDEO_PATH)
print("Video opened:", cap.isOpened())
if not cap.isOpened():
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
if fps == 0:
    fps = 30

frame_interval = fps * 2
frame_count = 0

previous_ids = set()
results_data = []


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 360))

   
    results = person_model.track(
        frame,
        persist=True,
        classes=[0],
        conf=0.25,
        verbose=False
    )

    current_ids = set()

    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            if box.id is None:
                continue

            track_id = int(box.id.item())
            current_ids.add(track_id)

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # PERSON BOX
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"ID {track_id}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

           
            person_roi = frame[y1:y2, x1:x2]
            if person_roi.size == 0:
                continue

            h, w = person_roi.shape[:2]
            blob = cv2.dnn.blobFromImage(
                person_roi, 1.0, (300, 300),
                (104.0, 177.0, 123.0)
            )

            face_net.setInput(blob)
            detections = face_net.forward()

            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > FACE_CONFIDENCE:
                    fx1 = int(detections[0, 0, i, 3] * w)
                    fy1 = int(detections[0, 0, i, 4] * h)
                    fx2 = int(detections[0, 0, i, 5] * w)
                    fy2 = int(detections[0, 0, i, 6] * h)

                    cv2.rectangle(
                        frame,
                        (x1 + fx1, y1 + fy1),
                        (x1 + fx2, y1 + fy2),
                        (255, 0, 0),
                        2
                    )

   
    if frame_count % frame_interval == 0:
        time_sec = frame_count // fps
        if time_sec >= WARMUP_SECONDS:
            entered = current_ids - previous_ids
            exited = previous_ids - current_ids

            results_data.append({
                "time_sec": time_sec,
                "people_count": len(current_ids),
                "entered": list(entered),
                "exited": list(exited)
            })

            print(
                f"Time: {time_sec}s | "
                f"Count: {len(current_ids)} | "
                f"Entered: {entered} | "
                f"Exited: {exited}"
            )

            previous_ids = current_ids.copy()

    cv2.imshow("People Counter", frame)

    if cv2.waitKey(1) == ord('q'):
        break

    frame_count += 1

cap.release()
cv2.destroyAllWindows()



output_path = os.path.join(BASE_DIR, "output.csv")
pd.DataFrame(results_data).to_csv(output_path, index=False)

print("Output_saved.csv")
