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

## Passo 5 — buscar os pedaços mais próximos

```bash
python src/retrieve.py
python src/retrieve.py "Qual é o endereço da biblioteca?"
```

O script transforma a pergunta em vetor e pede ao Chroma os pedaços mais próximos. Sem argumento, usa a pergunta padrão sobre o wifi. Ele imprime o texto, a fonte, o índice do pedaço e a distância. Se a coleção estiver vazia, avisa para rodar `python src/store.py` antes.

## Passo 6 — gerar a resposta com o Ollama

O Ollama precisa estar em execução. Este passo usa o modelo local `qwen3:1.7b`. Os valores padrão estão em `.env.example`:

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen3:1.7b
python src/generate.py
python src/generate.py "Qual é o endereço da biblioteca?"
```

O script busca os pedaços mais próximos, pede ao modelo para responder só com esses trechos e cita a fonte e o índice do pedaço. Ele imprime a resposta e as fontes usadas. Se o Ollama estiver parado ou o modelo faltar, mostra um erro em português.
