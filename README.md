# Chatbot RAG — Dias 1 a 3

Este repositório é o assistente que cresce ao longo do plano de estudos.

O Dia 1 carrega um TXT, divide em pedaços, gera embeddings, guarda no Chroma, busca os trechos mais próximos e responde com o Ollama, citando a fonte.

O Dia 2 migra os trechos para PostgreSQL + PGVector, mede a busca só vetorial, acrescenta full-text com RRF e testa rerank. A tabela das três versões está em `eval/comparacao.md`. Neste teste, a busca híbrida teve o melhor MRR, e o chat passou a usá-la.

O Dia 3 acrescenta um grafo no Neo4j à busca híbrida (v3) e compara com a v2. A v3 acertou 10 de 10 perguntas e a v2, 9 de 10, uma diferença pequena demais para trocar o chat, que continua na v2. Os números estão em `eval/comparacao_v3.md`.

![Arquitetura do chatbot RAG híbrido do Dia 2](docs/arquitetura.png)

Arquitetura do chat (v2, sem o grafo): os documentos TXT passam pelo Python, viram embeddings com Sentence Transformers e ficam no PostgreSQL + PGVector. Na consulta, o Python faz busca vetorial e busca léxica, junta os rankings com RRF e o Ollama `qwen3:1.7b` responde citando a fonte. O diagrama editável está em `docs/arquitetura.drawio`. A versão do Dia 1, com Chroma, ficou em `docs/arquitetura-dia1.png`.

## Preparação

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O Ollama precisa estar em execução. Este projeto usa o modelo local `qwen3:1.7b`. Os valores padrão estão em `.env.example`.

Para o Dia 2, suba o PostgreSQL com PGVector:

```bash
docker compose up -d
python src/store_pg.py
```

O banco fica em `127.0.0.1:5433`, para não conflitar com um Postgres local na porta 5432.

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

## Dia 2 — busca híbrida e medição

```bash
python src/evaluate.py vetorial
python src/evaluate.py hibrida
python src/evaluate.py rerank
python src/compare.py
python src/generate.py "O que significa o erro ERR-4032?"
python src/chat.py
```

A avaliação grava `eval/resultado_vetorial.json`, `eval/resultado_hibrida.json` e `eval/resultado_rerank.json`. O chat do Dia 2 busca no PGVector com a versão híbrida.

## Dia 3 — GraphRAG com Neo4j

```bash
docker compose up -d
pip install -r requirements.txt
python src/store_graph.py
python src/retrieve_graph.py "Em que andar fica o acervo da Helena Duarte?"
python src/evaluate_v3.py
```

O Neo4j abre em http://localhost:7474, com usuário `neo4j` e senha `ragragrag`.

- `src/extract_relations.py` extrai as relações dos arquivos 01 a 05 e grava `data/grafo/relacoes.json`, com o arquivo e o pedaço de origem. O resultado já está no repositório. Para refazer, rode `ollama pull qwen3:8b` antes; a extração levou cerca de 9 minutos em um Apple M3. O `qwen3:1.7b` errou demais nessa tarefa.
- `data/grafo/correcoes.json` guarda os ajustes aplicados às relações extraídas. Se a extração mudar e uma correção não encontrar sua relação, a carga para com um erro.
- `src/store_graph.py` aplica as correções, une nomes equivalentes e recria o grafo.
- `src/retrieve_graph.py` acha entidades na pergunta, segue até 2 relações e junta os pedaços de origem à busca híbrida com RRF.

Entidades: Pessoa, Local, Servico e Codigo. Relações: DIRIGE, RESPONSAVEL_POR, FICA_EM, OFERECE e USA_CODIGO.
