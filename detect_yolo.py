from ultralytics import YOLO
import cv2

def main():
    model = YOLO("runs/detect/credential_detector/weights/best.pt")

    cap = cv2.VideoCapture(0)  # webcam

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)

        annotated = results[0].plot()  # dibuja cajas

        cv2.imshow("Detección de credencial", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()