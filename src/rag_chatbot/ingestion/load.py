from pathlib import Path


def load_txt(path):
    return Path(path).read_text(encoding="utf-8")
