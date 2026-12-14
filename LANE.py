import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog

# ------------------------ SELECT VIDEO USING TKINTER ------------------------
def choose_video():
    root = tk.Tk()
    root.withdraw()  # hide the main window
    video_path = filedialog.askopenfilename(
        title="Select Lane Detection Video",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
    )
    return video_path

# ------------------------ REGION OF INTEREST ------------------------
def region_of_interest(img):
    height, width = img.shape[:2]
    polygon = np.array([[
        (0, height),
        (width, height),
        (width // 2 + 100, height // 2),
        (width // 2 - 100, height // 2)
    ]], np.int32)

    mask = np.zeros_like(img)
    cv2.fillPoly(mask, polygon, 255)
    roi = cv2.bitwise_and(img, mask)
    return roi

# ------------------------ DETECT LANE LINES ------------------------
def detect_lines(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    roi = region_of_interest(edges)
    lines = cv2.HoughLinesP(
        roi,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=40,
        maxLineGap=100
    )
    return lines

# ------------------------ CHECK IF CAR IS WITHIN LANE ------------------------
def check_lane_status(lines, frame):
    height, width = frame.shape[:2]
    center_x = width // 2

    left_lines = []
    right_lines = []

    if lines is None:
        return "Cannot Detect Lanes"

    for line in lines:
        x1, y1, x2, y2 = line[0]

        slope = (y2 - y1) / (x2 - x1 + 0.001)
        if slope < 0:
            left_lines.append((x1, y1, x2, y2))
        else:
            right_lines.append((x1, y1, x2, y2))

    if len(left_lines) == 0 or len(right_lines) == 0:
        return "Cannot Detect Lanes"

    # Take mid lane position
    lx = np.mean([l[0] for l in left_lines])
    rx = np.mean([r[0] for r in right_lines])
    mid_lane = (lx + rx) / 2

    # Check car center vs lane center
    if center_x < mid_lane - 50 or center_x > mid_lane + 50:
        return "Wrong Lane ❌"
    else:
        return "Correct Lane ✔️"

# ------------------------ MAIN PROGRAM ------------------------
video_path = choose_video()
if video_path == "":
    print("No video selected!")
    exit()

cap = cv2.VideoCapture(video_path)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    lines = detect_lines(frame)
    status = check_lane_status(lines, frame)

    # Draw lines
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    # Display lane status
    color = (0, 255, 0) if status == "Correct Lane ✔️" else (0, 0, 255)
    cv2.putText(frame, status, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)

    cv2.imshow("Lane Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
