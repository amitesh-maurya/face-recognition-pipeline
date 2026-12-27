# Face Recognition Pipeline

A small Gradio app that enrolls faces and recognizes them in uploaded images or webcam frames.

It uses `face_recognition` (dlib) for detection and 128-dimension embeddings, and a FAISS flat L2 index for matching.

## How it works

1. **Enroll**: upload an image and a person ID. The first face found is encoded and added to the index.
2. **Recognize**: upload an image or use the webcam. Each face is encoded and compared with the nearest enrolled embedding. A Euclidean distance below 0.6 counts as a match.
3. Every recognition attempt is written to `face_recog_audit.log`, encrypted with Fernet.

## Install

Python 3.11 or 3.12. `dlib` compiles from source, so CMake and a C++ compiler must be installed first.

```bash
git clone https://github.com/amitesh-maurya/face-recognition-pipeline.git
cd face-recognition-pipeline

python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration

```bash
cp .env.example .env
```

`AUDIT_LOG_KEY` is the Fernet key for the audit log. If it is not set, a temporary key is generated at startup and that run's log cannot be decrypted afterwards.

Generate a key:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Other settings (`DIST_THRESHOLD`, `EMBED_DIM`, gallery path) are constants in `core/config.py`.

## Run

```bash
python app.py
```

Open the local URL that Gradio prints. Uploads are limited to 10 MB.

## Project structure

```text
app.py                  entry point
core/config.py          settings and audit log key
core/gallery.py         FAISS index and enrolled IDs
core/face_utils.py      enroll and recognize
core/logging_crypto.py  encrypted audit log
ui/gradio_ui.py         Gradio interface
```

## Known limitations

- Enrolled faces live in memory and are lost when the app stops. `save_gallery()` exists but nothing calls it, and it writes a FAISS index to a path that `load_gallery()` reads as a numpy array.
- Detection uses the HOG model, which misses small or turned faces.
- `gallery_embeddings.npy` and the audit log hold biometric data. Both are git-ignored; keep them out of the repository.

## License

MIT. See [LICENSE](LICENSE).
