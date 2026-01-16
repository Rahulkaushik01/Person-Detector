# 👥 People Detection & Counting System (Video Based)

This project is a **computer vision based system** that detects people in a video, tracks them using unique IDs, and counts how many people are present at regular time intervals.  
It also identifies **who entered and who exited** the frame over time.

---

## 🔧 Tech Stack

- **Language:** Python  
- **Computer Vision:** OpenCV  
- **Person Detection:** YOLOv8 (Ultralytics)  
- **Tracking:** YOLOv8 built-in tracker (ByteTrack)  
- **Face Detection:** OpenCV DNN (only for visualization)  
- **Data Logging:** Pandas, CSV  

---

## 🔄 Project Pipeline

Video Input
→ Person Detection (YOLOv8)
→ Tracking & ID Assignment
→ People Counting (every 2 sec)
→ Entry / Exit Detection
→ CSV Output


---

## ✨ Features

- Detects people in video frames  
- Assigns tracking IDs to each person  
- Counts people every 2 seconds  
- Detects entry and exit events  
- Saves results in a CSV file  

---

## ⚠️ Note

- This project **does NOT perform face recognition**
- Face detection is used **only for drawing boxes**
- IDs are tracking-based, not identity-based

---

## 📌 Use Cases

- Classroom or lab monitoring  
- Footfall analysis  
- CCTV video analysis  
- Learning project for computer vision  

---

⭐ Star the repo if you like it!
