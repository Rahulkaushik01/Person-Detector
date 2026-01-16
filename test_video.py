import cv2
import os

video_path = "video/classroom_720p.mp4"

print("Current working directory:")
print(os.getcwd())

print("\nDoes video file exist?")
print(os.path.exists(video_path))

print("\nAbsolute path of video:")
print(os.path.abspath(video_path))

cap = cv2.VideoCapture(video_path)

print("\nVideo opened:", cap.isOpened())

ret, frame = cap.read()
print("First frame read:", ret)

cap.release()
