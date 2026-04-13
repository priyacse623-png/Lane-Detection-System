import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model (you can use dummy or skip if not available)
# model = load_model("lane_model.h5")

def preprocess(frame):
    img = cv2.resize(frame, (128, 128))
    img = img / 255.0
    return img.reshape(1, 128, 128, 3)

def dummy_model_predict(img):
    # Fake prediction (for demo if no model)
    gray = cv2.cvtColor((img[0]*255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    return mask

def process(frame):
    input_img = preprocess(frame)

    # prediction = model.predict(input_img)
    prediction = dummy_model_predict(input_img)

    mask = cv2.resize(prediction, (frame.shape[1], frame.shape[0]))

    colored_mask = np.zeros_like(frame)
    colored_mask[:, :, 1] = mask  # green channel

    output = cv2.addWeighted(frame, 1, colored_mask, 0.5, 0)

    cv2.putText(output, "Deep Learning Lane Detection",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2)

    return output


cap = cv2.VideoCapture("test_video")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = process(frame)
    cv2.imshow("DL Lane Detection", result)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()