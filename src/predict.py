from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="dataset/test-image.jpg",
    conf=0.25,
    save=True,
    show=False,
)

for result in results:
    for box in result.boxes:
        print(
            f"Vehicle detected: "
            f"Confidence {box.conf:.2f}, "
            f"Coordinates {box.xyxy.tolist()}"
        )

print("Prediction completed successfully!")