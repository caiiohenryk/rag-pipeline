# Comparação do Dia 2

15 perguntas, top 5, corpus com 16 pedaços.

| Versão | Recall@5 | MRR | Tempo médio |
|---|---|---|---|
| Vetorial | 1,00 | 0,8556 | 0,0878 s |
| Híbrida + RRF | 1,00 | 0,9556 | 0,0960 s |
| Híbrida + rerank | 1,00 | 0,9111 | 0,4377 s |

Neste teste, a busca híbrida teve o melhor MRR. O rerank não melhorou o ranking e ficou mais lento.
