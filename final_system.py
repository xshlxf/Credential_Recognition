import cv2
import numpy as np
import easyocr
from ultralytics import YOLO
import re
import os
import insightface
from insightface.app import FaceAnalysis

# ---------------------------------------------------
# Configuración
# ---------------------------------------------------
MODEL_PATH = "runs/detect/credential_detector/weights/best.pt"
DATABASE_DIR = "/Users/ashleypenanolasco/VisualStudio Repositories/Credential_Recognition/database_faces"
FACE_DISTANCE_THRESHOLD = 1.0   # Umbral de InsightFace + L2 norm
CONF_THRESHOLD = 0.5

# ---------------------------------------------------
# Cargar modelos
# ---------------------------------------------------
print("Cargando YOLO...")
model = YOLO(MODEL_PATH)

print("Cargando OCR...")
reader = easyocr.Reader(['es', 'en'], gpu=False)

print("Cargando InsightFace...")
face_app = FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=0, det_size=(640, 640))

# Crear carpeta si no existe
os.makedirs("outputs", exist_ok=True)

print("Sistema Iniciado.")

# ---------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------
def extraer_id(texto):
    """Extrae un número EXACTO de 6 dígitos."""
    match = re.search(r"\b\d{6}\b", texto)
    return match.group(0) if match else None


def get_face_embedding(img):
    """Extrae embedding facial con InsightFace."""
    if img is None or img.size == 0:
        return None
    faces = face_app.get(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not faces:
        return None
    return faces[0].embedding.astype("float32")


# ---------------------------------------------------
# Iniciar webcam
# ---------------------------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

# ---------------------------------------------------
# Loop principal
# ---------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    detected_id = None
    registered_embedding = None
    live_embedding = None
    access_text = "Esperando credencial..."
    access_color = (0, 255, 255)

    # ---------------------------------------------------
    # 1. Detectar credencial con YOLO
    # ---------------------------------------------------
    results = model(frame, conf=CONF_THRESHOLD, verbose=False)
    cred_crop = None
    cred_box = None

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls == 0:  # clase credencial
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cred_box = (x1, y1, x2, y2)
                PAD = 25
                x1p = max(0, x1 - PAD)
                y1p = max(0, y1 - PAD)
                x2p = min(frame.shape[1], x2 + PAD)
                y2p = min(frame.shape[0], y2 + PAD)

                cred_crop = frame[y1p:y2p, x1p:x2p]


                break
        if cred_crop is not None:
            break

    # ---------------------------------------------------
    # 2. OCR + extracción del ID (tu método exacto)
    # ---------------------------------------------------
    if cred_crop is not None and cred_crop.size > 0:
        cv2.imshow("Credencial Detectada", cred_crop)

        ocr_result = reader.readtext(cred_crop)
        texto_full = " ".join([t[1] for t in ocr_result])

        detected_id = extraer_id(texto_full)

        if detected_id:
            cv2.putText(frame, f"ID: {detected_id}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 3)
        else:
            cv2.putText(frame, "ID NO DETECTADO", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)

    # ---------------------------------------------------
    # 3. Buscar foto registrada según el ID
    # ---------------------------------------------------
    if detected_id:
        face_path = os.path.join(DATABASE_DIR, f"{detected_id}.jpg")
        if os.path.exists(face_path):
            student_face = cv2.imread(face_path)
            registered_embedding = get_face_embedding(student_face)
        else:
            access_text = f"ID {detected_id} NO registrado"
            access_color = (0,0,255)

    # ---------------------------------------------------
    # 4. Detectar rostro vivo con InsightFace
    # ---------------------------------------------------
    faces_live = face_app.get(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if faces_live:
        face_live = max(faces_live, key=lambda f: f.bbox[2]*f.bbox[3])
        x1, y1, x2, y2 = face_live.bbox.astype(int)
        cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
        cv2.putText(frame, "Rostro Vivo", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

        live_embedding = face_live.embedding.astype("float32")

    # ---------------------------------------------------
    # 5. MATCH FINAL: ID coincide + cara coincide
    # ---------------------------------------------------
    if registered_embedding is not None and live_embedding is not None:
        dist = np.linalg.norm(registered_embedding - live_embedding)

        if dist > FACE_DISTANCE_THRESHOLD:
            access_text = f"ACCESS GRANTED (dist={dist:.2f})"
            access_color = (0,255,0)
        else:
            access_text = f"ACCESS DENIED (dist={dist:.2f})"
            access_color = (0,0,255)

    # ---------------------------------------------------
    # Dibujar resultados finales
    # ---------------------------------------------------
    cv2.putText(frame, access_text, (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, access_color, 3)

    if cred_box:
        x1, y1, x2, y2 = cred_box
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    cv2.imshow("Sistema Final", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()