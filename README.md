# Chatbot RAG — Dias 1 a 4

Este repositório é o assistente que cresce ao longo do plano de estudos. Cada dia acrescenta uma capacidade e compara com a versão anterior.

O Dia 1 carrega um TXT, divide em pedaços, gera embeddings, guarda no Chroma, busca os trechos mais próximos e responde com o Ollama, citando a fonte.

O Dia 2 migra os trechos para PostgreSQL + PGVector, mede a busca só vetorial, acrescenta full-text com RRF e testa rerank. A tabela das três versões está em `evaluation/data/comparacao.md`. Neste teste, a busca híbrida teve o melhor MRR, e o chat passou a usá-la.

O Dia 3 acrescenta um grafo no Neo4j à busca híbrida (v3) e compara com a v2. A v3 acertou 10 de 10 perguntas e a v2, 9 de 10, uma diferença pequena demais para trocar o chat, que continua na v2. Os números estão em `evaluation/data/comparacao_v3.md`.

O Dia 4 dá decisão ao assistente. Um agente escolhe entre busca híbrida e consulta ao grafo, observa o retorno e só então responde. Há três implementações: Python puro, LangGraph e CrewAI com pesquisador e redator. Na pergunta “Em que andar fica o acervo da Helena Duarte?”, o agente único em Python puro acertou o térreo em 2,7 s; a dupla do CrewAI também acertou, em 18,3 s e com mais tokens.

![Arquitetura do assistente com agente do Dia 4](docs/arquitetura.png)

Arquitetura do Dia 4: a ingestão grava os trechos no PostgreSQL + PGVector e as relações no Neo4j. Na consulta, o agente decide se pede a busca híbrida, a consulta ao grafo, uma nova tentativa ou a resposta. O Ollama `qwen3:1.7b` redige o texto final citando a fonte. O diagrama editável está em `docs/arquitetura.drawio`. As versões anteriores ficaram em `docs/arquitetura-dia1.png` e `docs/arquitetura-dia2.png`.

O chat do terminal (`python -m rag_chatbot.chat`) continua no fluxo fixo da v2: busca híbrida e resposta. Os agentes do Dia 4 entram pelos comandos da seção correspondente.

## Estrutura

```
src/rag_chatbot/
├── config.py      endereços, modelos e caminhos
├── db.py          conexão e tabela no PostgreSQL
├── chat.py        conversa no terminal, ainda na v2
├── ingestion/     carregar, dividir, gerar embeddings e gravar no PGVector
├── retrieval/     busca vetorial, léxica, híbrida e rerank
├── graph/         extração, carga e busca no Neo4j
├── generation/    resposta com o Ollama
├── chroma/        versão do Dia 1
└── agent/         ciclo ReAct, LangGraph e CrewAI
evaluation/        scripts de avaliação, com perguntas e resultados em data/
tests/             testes sem banco nem modelo
data/              corpus e relações do grafo
docs/              diagramas de arquitetura
```

Rode os comandos a partir da raiz do projeto.

## Preparação

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

O Ollama precisa estar em execução. Este projeto usa o modelo local `qwen3:1.7b`. Os valores padrão estão em `.env.example`.

Suba o PostgreSQL com PGVector e o Neo4j:

```bash
docker compose up -d
python -m rag_chatbot.ingestion.store_pg
python -m rag_chatbot.graph.store
```

O PostgreSQL fica em `127.0.0.1:5433`, para não conflitar com um Postgres local na porta 5432. O Neo4j abre em http://localhost:7474, com usuário `neo4j` e senha `ragragrag`.

## Dia 1 — RAG com Chroma

```bash
python -m rag_chatbot.ingestion.chunk
python -m rag_chatbot.ingestion.embed
python -m rag_chatbot.chroma.store
python -m rag_chatbot.chroma.retrieve "Qual é o endereço da biblioteca?"
python -m rag_chatbot.generation.generate "Qual é o endereço da biblioteca?"
```

O chunk usa 400 caracteres e sobreposição de 80. A busca no Chroma imprime texto, fonte, índice e distância. A geração responde só com os trechos recuperados e cita a fonte.

A versão do Dia 1 está em `docs/arquitetura-dia1.png`.

## Dia 2 — busca híbrida e medição

```bash
python -m evaluation.evaluate vetorial
python -m evaluation.evaluate hibrida
python -m evaluation.evaluate rerank
python -m evaluation.compare
python -m rag_chatbot.generation.generate "O que significa o erro ERR-4032?"
python -m rag_chatbot.chat
```

A avaliação grava `evaluation/data/resultado_vetorial.json`, `evaluation/data/resultado_hibrida.json` e `evaluation/data/resultado_rerank.json`. O chat busca no PGVector com a versão híbrida. A arquitetura dessa etapa está em `docs/arquitetura-dia2.png`.

## Dia 3 — GraphRAG com Neo4j

```bash
python -m rag_chatbot.graph.store
python -m rag_chatbot.graph.retrieve "Em que andar fica o acervo da Helena Duarte?"
python -m evaluation.evaluate_v3
```

- `src/rag_chatbot/graph/extract.py` extrai as relações dos arquivos 01 a 05 e grava `data/grafo/relacoes.json`, com o arquivo e o pedaço de origem. O resultado já está no repositório. Para refazer, rode `ollama pull qwen3:8b` antes; a extração levou cerca de 9 minutos em um Apple M3. O `qwen3:1.7b` errou demais nessa tarefa.
- `data/grafo/correcoes.json` guarda os ajustes aplicados às relações extraídas. Se a extração mudar e uma correção não encontrar sua relação, a carga para com um erro.
- `src/rag_chatbot/graph/store.py` aplica as correções, une nomes equivalentes e recria o grafo.
- `src/rag_chatbot/graph/retrieve.py` acha entidades na pergunta, segue até 2 relações e junta os pedaços de origem à busca híbrida com RRF.

Entidades: Pessoa, Local, Servico e Codigo. Relações: DIRIGE, RESPONSAVEL_POR, FICA_EM, OFERECE e USA_CODIGO.

## Dia 4 — agentes

O agente tem duas ferramentas: `busca_hibrida` e `consulta_grafo`. O modelo só pede a ferramenta; a aplicação executa e devolve o resultado. O ciclo para quando há resposta, quando o contexto não chega, ou no teto de 6 passos.

```bash
python -m rag_chatbot.agent "Em que andar fica o acervo da Helena Duarte?"
python -m rag_chatbot.agent "Qual é o telefone da recepção?"
python -m rag_chatbot.agent.graph_cli "Em que andar fica o acervo da Helena Duarte?"
python -m rag_chatbot.agent.crew_cli "Em que andar fica o acervo da Helena Duarte?"
```

- `src/rag_chatbot/agent/loop.py` é o ciclo em Python puro: pensar, agir, observar e repetir.
- `src/rag_chatbot/agent/graph.py` desenha o mesmo fluxo em LangGraph, com os estados `pensar`, `agir` e `parar`.
- `src/rag_chatbot/agent/crew.py` monta pesquisador e redator no CrewAI. O pesquisador usa as ferramentas; o redator escreve só com o material da pesquisa.

Sem argumento, os três comandos usam a pergunta da Helena Duarte. No terminal, o agente em Python puro e o de LangGraph imprimem cada decisão, argumento e observação.

## Testes

```bash
pip install -e ".[dev]"
pytest
```
