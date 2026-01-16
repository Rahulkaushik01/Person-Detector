# 👥 People Detection, Tracking & Counting System (Video Based)

This project is a **computer vision based video analytics system** that detects people in a video, tracks them using unique IDs, and counts how many people are present at fixed time intervals.  
It also detects **faces inside each detected person** using a Caffe-based deep learning model (for visualization only).

---

## 🔧 Tech Stack

- **Language:** Python  
- **Computer Vision:** OpenCV  
- **Person Detection:** YOLOv8 (Ultralytics)  
- **Tracking:** YOLOv8 built-in tracker (ByteTrack)  
- **Face Detection:**  
  - OpenCV DNN  
  - Caffe model (`res10_300x300_ssd_iter_140000.caffemodel`)  
  - `deploy.prototxt`  
- **Data Logging:** Pandas, CSV  

---

## 🔄 Project Pipeline

Video Input
→ Person Detection (YOLOv8)
→ Person Tracking & ID Assignment
→ Face Detection (Caffe DNN)
→ People Counting (every 2 sec)
→ Entry / Exit Detection
→ CSV Output


---

## ✨ Features

- Detects people in video frames  
- Tracks each person using unique IDs  
- Detects faces inside person bounding boxes  
- Counts people every 2 seconds  
- Detects entry and exit events  
- Saves results in a CSV file  

---

## ⚠️ Note

- This project **does NOT perform face recognition**
- Face detection is used **only for visualization**
- IDs are tracking-based, not identity-based

---

## 📌 Use Cases

- Classroom or lab monitoring  
- Footfall analysis  
- CCTV video analysis  
- Computer vision learning project  

---
