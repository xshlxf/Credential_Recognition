from ultralytics import YOLO
import cv2
import time
import os

def main():
    # Ruta del modelo entrenado
    model_path = "runs/detect/credential_detector/weights/best.pt"
    model = YOLO(model_path)

    # Abrir cámara (0 = webcam por defecto)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("No se pudo acceder a la cámara.")
        return
    
    print("Cámara iniciada. Presiona 'C' para recortar credencial o 'Q' para salir.")

    save_dir = "crops"
    os.makedirs(save_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error al leer la cámara.")
            break

        # Ejecutar detección
        results = model(frame, conf=0.5)

        # Dibujar bounding box en el frame
        boxes = results[0].boxes

        best_box = None
        if len(boxes) > 0:
            # Seleccionar la detección con mayor confianza
            best_box = max(boxes, key=lambda b: float(b.conf[0]))
            x1, y1, x2, y2 = map(int, best_box.xyxy[0])
            confidence = float(best_box.conf[0])

            # Dibujar rectángulo
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Credencial {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # Mostrar cámara
        cv2.imshow("Deteccion de Credencial", frame)

        key = cv2.waitKey(1) & 0xFF

        # ----- C para recortar -----
        if key == ord('c') and best_box is not None:
            timestamp = int(time.time())
            crop_name = f"{save_dir}/credential_crop_{timestamp}.jpg"

            x1, y1, x2, y2 = map(int, best_box.xyxy[0])
            crop = frame[y1:y2, x1:x2]

            cv2.imwrite(crop_name, crop)
            print(f"Credencial recortada: {crop_name}")

        # ----- Q para salir -----
        if key == ord('q'):
            print("Saliendo...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()