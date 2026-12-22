# Comparação do Dia 3: v2 (híbrida) e v3 (híbrida + grafo)

10 perguntas, top 5, respostas do `qwen3:1.7b` com temperatura 0. Grafo extraído com `qwen3:8b` dos arquivos 01 a 05, com 27 relações.

| Medida | v2 | v3 |
|---|---|---|
| Multi-hop: respostas certas | 4/5 | 5/5 |
| Multi-hop: todos os trechos necessários no top 5 | 4/5 | 5/5 |
| Simples: respostas certas | 5/5 | 5/5 |
| Citação de fonte errada, nas 10 respostas | 0 | 1 |
| MRR nas 15 perguntas do Dia 2 | 0,9556 | 0,8889 |
| Tempo de busca, mediana | 14,2 ms | 24,2 ms |

A diferença está na pergunta 4. O grafo ligou `ERR-4032` ao pedaço `03_sistemas.txt:0`, que a v2 deixou fora do top 5. Foi uma única relação, não um caminho de vários saltos.

Com poucos trechos, a diferença também é sensível à ordem dos pedaços empatados na busca léxica. Antes de o desempate ser fixado pelo id, a v2 chegou a acertar a pergunta 4 em uma das rodadas.

Limites: são só 10 perguntas e 16 pedaços, e o top 5 já cobre quase um terço do corpus. Uma pergunta de diferença não prova que a v3 é melhor.
