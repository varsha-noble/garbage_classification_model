import os
import cv2
from ultralytics import YOLO

# 1. Load your manual model
model = YOLO("best.pt")

# 2. Run the AI on your manual test image
# conf=0.25 means it shows objects it is at least 25% sure about
results = model.predict(source="test1.jpg", conf=0.25, save=True)

# 3. Print the text results to your terminal screen
print("\n--- MANUAL TEST RESULTS ---")
for result in results:
    for box in result.boxes:
        class_id = int(box.cls)
        class_name = model.names[class_id]
        confidence = float(box.conf)
        print(f"The AI found: {class_name} ({confidence * 100:.2f}% confidence)")

# 4. Find where YOLO saved the visual output image
save_dir = results[0].save_dir
print(f"Visual prediction saved to folder: {save_dir}")
print("---------------------------\n")
