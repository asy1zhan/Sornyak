from ultralytics import YOLO
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent.parent

    dataset_yaml = root / "data" / "data.yaml"
    print("Используем датасет:", dataset_yaml)

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(dataset_yaml),
        epochs=50,
        imgsz=640,
        batch=16,
        name="smartweed_model",
        project=str(root / "runs"),
        pretrained=True
    )

    print("\n=== Обучение завершено ===")
    print("Лучшая модель:", results.save_dir / "weights" / "best.pt")

if __name__ == "__main__":
    main()
