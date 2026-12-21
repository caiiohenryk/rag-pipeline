from pathlib import Path


def load_txt(path):
    """Lê um arquivo .txt e devolve o texto completo."""
    return Path(path).read_text(encoding="utf-8")
