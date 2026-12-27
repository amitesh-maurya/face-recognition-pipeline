from core import load_gallery
from ui import build_ui

if __name__ == "__main__":
    load_gallery()
    build_ui().launch(max_file_size="10mb")
