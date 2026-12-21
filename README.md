# Chatbot RAG básico — Dia 1

Este repositório é o projeto do Dia 1: um chatbot RAG básico.

O fluxo do dia 1 é: carregar o TXT, dividir em pedaços, gerar embeddings com Sentence Transformers, guardar no Chroma, buscar os trechos mais próximos e responder com o Ollama, citando a fonte.

![Arquitetura do chatbot RAG do Dia 1](docs/arquitetura.png)

Arquitetura do Dia 1: o documento TXT passa pelo Python, vira embeddings com Sentence Transformers e fica no Chroma. A pergunta é respondida pelo Ollama `qwen3:1.7b` com os trechos guardados no Chroma.

## Preparação

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O Ollama precisa estar em execução. Este projeto usa o modelo local `qwen3:1.7b`. Os valores padrão estão em `.env.example`.

## Passo 2 — carregar e dividir o texto

```bash
python src/chunk.py
```

O script lê `data/amostra.txt` e imprime cada pedaço com o índice. O tamanho do pedaço é 400 caracteres e a sobreposição é 80.

## Passo 3 — gerar embeddings

```bash
python src/embed.py
```

O script lê `data/amostra.txt`, divide o texto em pedaços e gera um vetor para cada pedaço. Ele imprime o nome do modelo, a quantidade de pedaços e a dimensão do vetor.

## Passo 4 — guardar no Chroma

```bash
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

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen3:1.7b
python src/generate.py
python src/generate.py "Qual é o endereço da biblioteca?"
```

O script busca os pedaços mais próximos, pede ao modelo para responder só com esses trechos e cita a fonte e o índice do pedaço. Ele imprime a resposta e as fontes usadas. Se o Ollama estiver parado ou o modelo faltar, mostra um erro em português.

## Passo 7 — conversar no terminal

```bash
python src/chat.py
```

Se a coleção do Chroma estiver vazia, o chat indexa `data/amostra.txt` antes de começar. Depois lê perguntas até você digitar `sair`, `exit` ou `quit`. Para cada pergunta, imprime a resposta e as fontes usadas. Uma linha vazia só pede outra pergunta.
