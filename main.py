import cv2
import numpy as np
import os

video_path = "test_video"

# Check video exists
if not os.path.exists(video_path):
    print("❌ Error: Video file not found!")
    exit()

def region_of_interest(img, vertices):
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(img, mask)

def draw_lines(img, lines):
    line_img = np.zeros_like(img)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_img, (x1, y1), (x2, y2), (0, 255, 0), 5)

    return cv2.addWeighted(img, 0.8, line_img, 1, 1)

def process(frame):
    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)

    roi = np.array([[
        (0, height),
        (width//2, height//2),
        (width, height)
    ]], dtype=np.int32)

    cropped = region_of_interest(edges, roi)

    lines = cv2.HoughLinesP(
        cropped,
        2,
        np.pi/180,
        50,
        minLineLength=40,
        maxLineGap=100
    )

    output = draw_lines(frame, lines)

    cv2.putText(output, "LANE DETECTION ACTIVE",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2)

    return output


cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Error: Cannot open video")
    exit()

print("✅ Running... Press Q to exit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("⚠ Video ended")
        break

    frame = process(frame)

    cv2.imshow("Lane Detection", frame)

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


print("✅ Done Successfully")