import cv2
import os
from datetime import datetime

OUT_DIR = "../data/images"
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    cap = cv2.VideoCapture(0) 
    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return

    print("Нажимай [SPACE], чтобы сохранить кадр, [q] — выйти")

    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Кадр не прочитан")
            break

        cv2.imshow("capture", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):  # пробел
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"img_{ts}.jpg"
            path = os.path.join(OUT_DIR, filename)
            cv2.imwrite(path, frame)
            i += 1
            print(f"[{i}] Сохранено: {path}")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
