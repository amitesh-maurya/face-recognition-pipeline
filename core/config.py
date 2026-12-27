import os
from cryptography.fernet import Fernet
from dotenv import load_dotenv

load_dotenv()

TITLE = "Real-Time Face Recognition"
DESC = "Desktop surveillance & social media ingestion pipeline"

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
GALLERY_EMB_PATH = os.path.join(BASE_DIR, "gallery_embeddings.npy")

EMBED_DIM = 128
DIST_THRESHOLD = 0.6

# Audit log entries can only be read back with the key that wrote them,
# so a key generated at startup makes that run's log unreadable afterwards.
_audit_key = os.environ.get("AUDIT_LOG_KEY")
if not _audit_key:
    print("[Config] AUDIT_LOG_KEY is not set. Using a temporary key; this run's audit log cannot be decrypted later.")
    _audit_key = Fernet.generate_key()
FERNET = Fernet(_audit_key)

STREAMING_MODE: bool = False  # True for webcam streaming, False for upload+webcam
