from ultralytics import YOLO
import cv2
import numpy as np
import time
import os

# -------------------------------------------------------------
#                1. PREPROCESSING PIPELINE
# -------------------------------------------------------------

def preprocess_card(img):
    """Aplica mejoras visuales a la credencial."""

    # --- Convertir a LAB para aumentar contraste ---
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # CLAHE para mejorar el contraste de la capa L
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    L2 = clahe.apply(L)
    lab = cv2.merge([L2, A, B])
    img_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # --- Reducción ligera de ruido ---
    denoised = cv2.fastNlMeansDenoisingColored(img_clahe, None, 7, 7, 7, 15)

    # --- Enfoque (Sharpening) ---
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(denoised, -1, kernel)

    # --- Normalización de colores ---
    normalized = cv2.normalize(sharpened, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    return normalized

# -------------------------------------------------------------
#                2. WEBCAM + YOLO + CROPPING
# -------------------------------------------------------------

def main():
    model = YOLO("runs/detect/credential_detector/weights/best.pt")
    print("Model loaded successfully.")

    model = YOLO("runs/detect/credential_detector/weights/best.pt")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    os.makedirs("crops_preprocessed", exist_ok=True)

    print("Press 'C' to capture and preprocess a credential, 'Q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detección
        results = model(frame, conf=0.5)
        boxes = results[0].boxes

        best_box = None
        if len(boxes) > 0:
            best_box = max(boxes, key=lambda b: float(b.conf[0]))

            x1, y1, x2, y2 = map(int, best_box.xyxy[0])
            conf = float(best_box.conf[0])

            # Dibujar bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"Credencial {conf:.2f}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

        cv2.imshow("Deteccion", frame)

        key = cv2.waitKey(1) & 0xFF

        # Guardar y procesar
        if key == ord('c') and best_box is not None:
            x1, y1, x2, y2 = map(int, best_box.xyxy[0])
            crop = frame[y1:y2, x1:x2]

            # Aplicar pipeline
            processed = preprocess_card(crop)

            filename = f"crops_preprocessed/card_{int(time.time())}.jpg"
            cv2.imwrite(filename, processed)
if __name__ == "__main__":
    main()