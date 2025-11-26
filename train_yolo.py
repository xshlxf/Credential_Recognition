from ultralytics import YOLO

def main():
    model = YOLO("yolov8s.pt")  # modelo base liviano

    model.train(
        data="yolo_config.yaml",
        epochs=150,
        imgsz=640,
        batch=8,
        device="mps",

        # Aumentos
        hsv_h=0.015,
        hsv_s=0.3,
        hsv_v=0.3,
        scale=0.5,
        degrees=10,
        translate=0.05,

        # Optimización
        lr0=0.0005,
        workers=2,

        # Checkpoints
        save=True,
        save_period=10,
        name="credential_detector"
    )

if __name__ == "__main__":
    main()