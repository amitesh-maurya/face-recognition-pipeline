import re
import cv2
import numpy as np
import face_recognition
from .gallery import index, id_to_metadata
from .config import DIST_THRESHOLD
from .logging_crypto import audit_log

PERSON_ID_RE = re.compile(r"[\w .@-]{1,64}")

def recognize_image(frame):
    if frame is None:
        return None

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    locations = face_recognition.face_locations(rgb, model="hog")
    encodings = face_recognition.face_encodings(rgb, locations)

    for loc, emb in zip(locations, encodings):
        emb = np.array([emb], dtype="float32")
        D, I = index.search(emb, k=1)
        # IndexFlatL2 returns squared distances; DIST_THRESHOLD is a plain Euclidean distance.
        dist, idx = float(np.sqrt(D[0][0])), int(I[0][0])

        status = "match" if dist < DIST_THRESHOLD else "no_match"
        color = (0, 255, 0) if status == "match" else (0, 0, 255)

        top, right, bottom, left = loc
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, f"{status} ({dist:.2f})", (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Embeddings loaded from disk have no ID entry, only ones enrolled in this session do.
        matched = status == "match" and idx < len(id_to_metadata)
        audit_log({
            "status": status,
            "distance": dist,
            "bbox": [left, top, right, bottom],
            "id": id_to_metadata[idx] if matched else None
        })

    return frame

def enroll_image(frame, person_id):
    if frame is None:
        return "No image provided", None

    person_id = (person_id or "").strip()
    if not PERSON_ID_RE.fullmatch(person_id):
        return "Person ID must be 1-64 letters, digits, spaces or . _ - @", frame

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    locations = face_recognition.face_locations(rgb, model="hog")
    encodings = face_recognition.face_encodings(rgb, locations)

    if not encodings:
        return "No face found", frame

    # One ID per index row, so only the first face in the image is enrolled.
    index.add(np.array(encodings[:1], dtype="float32"))
    id_to_metadata.append(person_id)

    return f"Enrolled {person_id}", frame
