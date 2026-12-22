# Chatbot RAG — Dias 1 a 3

Este repositório é o assistente que cresce ao longo do plano de estudos.

O Dia 1 carrega um TXT, divide em pedaços, gera embeddings, guarda no Chroma, busca os trechos mais próximos e responde com o Ollama, citando a fonte.

O Dia 2 migra os trechos para PostgreSQL + PGVector, mede a busca só vetorial, acrescenta full-text com RRF e testa rerank. A tabela das três versões está em `evaluation/data/comparacao.md`. Neste teste, a busca híbrida teve o melhor MRR, e o chat passou a usá-la.

O Dia 3 acrescenta um grafo no Neo4j à busca híbrida (v3) e compara com a v2. A v3 acertou 10 de 10 perguntas e a v2, 9 de 10, uma diferença pequena demais para trocar o chat, que continua na v2. Os números estão em `evaluation/data/comparacao_v3.md`.

![Arquitetura do chatbot RAG híbrido do Dia 2](docs/arquitetura.png)

Arquitetura do chat (v2, sem o grafo): os documentos TXT passam pelo Python, viram embeddings com Sentence Transformers e ficam no PostgreSQL + PGVector. Na consulta, o Python faz busca vetorial e busca léxica, junta os rankings com RRF e o Ollama `qwen3:1.7b` responde citando a fonte. O diagrama editável está em `docs/arquitetura.drawio`. A versão do Dia 1, com Chroma, ficou em `docs/arquitetura-dia1.png`.

## Estrutura

```
src/rag_chatbot/
├── config.py      endereços, modelos e caminhos
├── db.py          conexão e tabela no PostgreSQL
├── chat.py        conversa no terminal
├── ingestion/     carregar, dividir, gerar embeddings e gravar no PGVector
├── retrieval/     busca vetorial, léxica, híbrida e rerank
├── graph/         extração, carga e busca no Neo4j
├── generation/    resposta com o Ollama
└── chroma/        versão do Dia 1
evaluation/        scripts de avaliação, com perguntas e resultados em data/
tests/             testes sem banco nem modelo
data/              corpus e relações do grafo
```

Rode os comandos a partir da raiz do projeto.

## Preparação

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

O Ollama precisa estar em execução. Este projeto usa o modelo local `qwen3:1.7b`. Os valores padrão estão em `.env.example`.

Para o Dia 2, suba o PostgreSQL com PGVector:

```bash
docker compose up -d
python -m rag_chatbot.ingestion.store_pg
```

O banco fica em `127.0.0.1:5433`, para não conflitar com um Postgres local na porta 5432.

## Passo 2 — carregar e dividir o texto

```bash
python -m rag_chatbot.ingestion.chunk
```

O script lê `data/amostra.txt` e imprime cada pedaço com o índice. O tamanho do pedaço é 400 caracteres e a sobreposição é 80.

## Passo 3 — gerar embeddings

```bash
python -m rag_chatbot.ingestion.embed
```

O script lê `data/amostra.txt`, divide o texto em pedaços e gera um vetor para cada pedaço. Ele imprime o nome do modelo, a quantidade de pedaços e a dimensão do vetor.

## Passo 4 — guardar no Chroma

```bash
python -m rag_chatbot.chroma.store
```

O script lê `data/amostra.txt`, gera os embeddings e grava os pedaços em `chroma_db/`. Ele imprime o nome da coleção e quantos pedaços foram armazenados. Rodar de novo atualiza os mesmos ids e não duplica os pedaços.

## Passo 5 — buscar os pedaços mais próximos

```bash
python -m rag_chatbot.chroma.retrieve
python -m rag_chatbot.chroma.retrieve "Qual é o endereço da biblioteca?"
```

O script transforma a pergunta em vetor e pede ao Chroma os pedaços mais próximos. Sem argumento, usa a pergunta padrão sobre o wifi. Ele imprime o texto, a fonte, o índice do pedaço e a distância. Se a coleção estiver vazia, avisa para rodar `python -m rag_chatbot.chroma.store` antes.

## Passo 6 — gerar a resposta com o Ollama

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen3:1.7b
python -m rag_chatbot.generation.generate
python -m rag_chatbot.generation.generate "Qual é o endereço da biblioteca?"
```

O script busca os pedaços mais próximos, pede ao modelo para responder só com esses trechos e cita a fonte e o índice do pedaço. Ele imprime a resposta e as fontes usadas. Se o Ollama estiver parado ou o modelo faltar, mostra um erro em português.

## Passo 7 — conversar no terminal

```bash
python -m rag_chatbot.chat
```

Se a coleção do Chroma estiver vazia, o chat indexa `data/amostra.txt` antes de começar. Depois lê perguntas até você digitar `sair`, `exit` ou `quit`. Para cada pergunta, imprime a resposta e as fontes usadas. Uma linha vazia só pede outra pergunta.

## Dia 2 — busca híbrida e medição

```bash
python -m evaluation.evaluate vetorial
python -m evaluation.evaluate hibrida
python -m evaluation.evaluate rerank
python -m evaluation.compare
python -m rag_chatbot.generation.generate "O que significa o erro ERR-4032?"
python -m rag_chatbot.chat
```

A avaliação grava `evaluation/data/resultado_vetorial.json`, `evaluation/data/resultado_hibrida.json` e `evaluation/data/resultado_rerank.json`. O chat do Dia 2 busca no PGVector com a versão híbrida.

## Dia 3 — GraphRAG com Neo4j

```bash
docker compose up -d
pip install -e .
python -m rag_chatbot.graph.store
python -m rag_chatbot.graph.retrieve "Em que andar fica o acervo da Helena Duarte?"
python -m evaluation.evaluate_v3
```

O Neo4j abre em http://localhost:7474, com usuário `neo4j` e senha `ragragrag`.

- `src/rag_chatbot/graph/extract.py` extrai as relações dos arquivos 01 a 05 e grava `data/grafo/relacoes.json`, com o arquivo e o pedaço de origem. O resultado já está no repositório. Para refazer, rode `ollama pull qwen3:8b` antes; a extração levou cerca de 9 minutos em um Apple M3. O `qwen3:1.7b` errou demais nessa tarefa.
- `data/grafo/correcoes.json` guarda os ajustes aplicados às relações extraídas. Se a extração mudar e uma correção não encontrar sua relação, a carga para com um erro.
- `src/rag_chatbot/graph/store.py` aplica as correções, une nomes equivalentes e recria o grafo.
- `src/rag_chatbot/graph/retrieve.py` acha entidades na pergunta, segue até 2 relações e junta os pedaços de origem à busca híbrida com RRF.

Entidades: Pessoa, Local, Servico e Codigo. Relações: DIRIGE, RESPONSAVEL_POR, FICA_EM, OFERECE e USA_CODIGO.

## Testes

```bash
pip install -e ".[dev]"
pytest
```
