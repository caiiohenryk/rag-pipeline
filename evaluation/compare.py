import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_FILES = [
    PROJECT_ROOT / "evaluation" / "data" / "resultado_vetorial.json",
    PROJECT_ROOT / "evaluation" / "data" / "resultado_hibrida.json",
    PROJECT_ROOT / "evaluation" / "data" / "resultado_rerank.json",
]


def load_summary(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["resumo"]


if __name__ == "__main__":
    print("versão            Recall@5    MRR      tempo_médio_s")
    print("----------------  --------  ------  ---------------")

    best = None
    for path in RESULT_FILES:
        if not path.exists():
            print(f"Falta {path.relative_to(PROJECT_ROOT)}. Rode a avaliação dessa versão.")
            raise SystemExit(1)
        summary = load_summary(path)
        print(
            f"{summary['versao']:<16}  "
            f"{summary['recall_at_5']:<8}  "
            f"{summary['mrr']:<6}  "
            f"{summary['tempo_medio_s']}"
        )
        if best is None or summary["mrr"] > best["mrr"]:
            best = summary

    print()
    print(f"Melhor MRR neste teste: {best['versao']}")
