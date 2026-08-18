import cv2
from ultralytics import YOLO

# 1. Load your trained model
model = YOLO("best.pt")

# 2. Open the webcam (0 = default camera, change to 1/2 if needed)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open the webcam.")
    exit()

print("Webcam detection started.")
print("Press 'q' to quit, 's' to save the current frame with predictions.")

frame_num = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Failed to grab a frame from the webcam.")
        break

    # 3. Run the AI on the live frame
    results = model.predict(source=frame, conf=0.25, verbose=False)

    # 4. Draw bounding boxes + labels on the frame
    annotated = results[0].plot()

    # 5. Show the live feed
    cv2.imshow("Garbage Classification - Live Webcam", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        save_path = f"webcam_capture_{frame_num}.jpg"
        cv2.imwrite(save_path, annotated)
        print(f"Saved: {save_path}")
        frame_num += 1

# 6. Clean up
cap.release()
cv2.destroyAllWindows()
print("Webcam detection stopped.")