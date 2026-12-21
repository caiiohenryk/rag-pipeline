# Chatbot RAG básico — Dia 1

Este repositório é o projeto do Dia 1: um chatbot RAG básico.

Os próximos passos serão adicionados um de cada vez.

## Passo 2 — carregar e dividir o texto

Com o ambiente virtual ativo, na pasta do projeto:

```bash
python src/chunk.py
```

O script lê `data/amostra.txt` e imprime cada pedaço com o índice. O tamanho do pedaço é 400 caracteres e a sobreposição é 80.

## Passo 3 — gerar embeddings

```bash
pip install -r requirements.txt
python src/embed.py
```

O script lê `data/amostra.txt`, divide o texto em pedaços e gera um vetor para cada pedaço. Ele imprime o nome do modelo, a quantidade de pedaços e a dimensão do vetor.

## Passo 4 — guardar no Chroma

```bash
pip install -r requirements.txt
python src/store.py
```

O script lê `data/amostra.txt`, gera os embeddings e grava os pedaços em `chroma_db/`. Ele imprime o nome da coleção e quantos pedaços foram armazenados. Rodar de novo atualiza os mesmos ids e não duplica os pedaços.
