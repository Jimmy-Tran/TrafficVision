from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    results = model.train(
        data="dataset/data.yaml",
        epochs=30,
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0,
        project="outputs",
        name="trafficvision_ai",
        patience=10,
    )

    print(results)

if __name__ == "__main__":
    main()