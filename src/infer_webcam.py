import cv2
import time
from ultralytics import YOLO

# === ПУТЬ К МОДЕЛИ ===
# Вариант 1: стандартная COCO-модель (для теста пайплайна)
MODEL_PATH = "../runs/smartweed_model/weights/best.pt"
# Вариант 2: своя модель
# MODEL_PATH = "../runs/smartweed_proto/weights/best.pt"


def main():
    # загружаем модель
    model = YOLO(MODEL_PATH)

    # открываем веб-камеру (0 — первая камера)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return

    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Кадр не получен")
            break

        # инференс (conf можно крутить)
        results = model(frame, imgsz=640, conf=0.5)[0]

        # рисуем детекции (YOLO сам умеет)
        annotated_frame = results.plot()

        # считаем FPS
        curr_time = time.time()
        dt = curr_time - prev_time
        prev_time = curr_time
        fps = 1.0 / dt if dt > 0 else fps

        # выводим FPS
        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )

        # показываем окно
        cv2.imshow("SmartWeed realtime", annotated_frame)

        # выход по клавише q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
