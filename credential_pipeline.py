import cv2
import numpy as np
import easyocr
from ultralytics import YOLO
import re
import os

# ---------------------------------------------------
# 1. Cargar modelo YOLO y OCR
# ---------------------------------------------------
model = YOLO("runs/detect/credential_detector/weights/best.pt")
reader = easyocr.Reader(['es', 'en'])

# Crear carpeta para guardar outputs si no existe
os.makedirs("outputs", exist_ok=True)

print("starting credential detection...")

# ---------------------------------------------------
# 2. Iniciar webcam
# ---------------------------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("cannot open webcam.")
    exit()

print("camera ready.")

# ---------------------------------------------------
# 3. Función para detectar un ID válido
# ---------------------------------------------------
def extraer_id(texto):
    """
    Busca un número EXACTO de 6 dígitos.
    Retorna el ID o None.
    """
    match = re.search(r"\b\d{6}\b", texto)
    if match:
        return match.group(0)
    return None

# ---------------------------------------------------
# 4. Loop principal
# ---------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("error reading frame.")
        break

    # Hacer detección
    results = model(frame, verbose=False)

    # Dibujar detecciones
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            # Solo la clase "credential" = ID 0
            if cls == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, "Credencial", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

                # Recortar credencial
                cred_crop = frame[y1:y2, x1:x2]

                if cred_crop.size > 0:
                    # Mostrar crop en ventana pequeña
                    cv2.imshow("Credencial detectada", cred_crop)

                    # -------------------------------------------
                    # 5. OCR sobre el recorte
                    # -------------------------------------------
                    ocr_result = reader.readtext(cred_crop)

                    texto_concatenado = " ".join([t[1] for t in ocr_result])

                    # Buscar ID de 6 dígitos
                    student_id = extraer_id(texto_concatenado)

                    if student_id:
                        print(f"ID detectado: {student_id}")

                        # -------------------------------------------
                        # 6. Guardar ID en archivo
                        # -------------------------------------------
                        with open("outputs/student_id.txt", "w") as f:
                            f.write(student_id)

                        cv2.putText(frame, f"ID: {student_id}", (x1, y2 + 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                    else:
                        cv2.putText(frame, "ID no detectado", (x1, y2 + 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    # Mostrar ventana principal
    cv2.imshow("Detector de Credencial", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC para salir
        break

cap.release()
cv2.destroyAllWindows()
