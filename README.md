# Chatbot RAG básico — Dia 1

Este repositório é o projeto do Dia 1: um chatbot RAG básico.

Os próximos passos serão adicionados um de cada vez.

## Passo 3 — gerar embeddings

Com o ambiente virtual ativo, na pasta do projeto:

```bash
pip install -r requirements.txt
python src/embed.py
```

O script lê `data/amostra.txt`, divide o texto em pedaços e gera um vetor para cada pedaço. Ele imprime o nome do modelo, a quantidade de pedaços e a dimensão do vetor.
