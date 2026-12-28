# Eval results

Written by `make eval`. Don't edit it by hand: CI replays the recording and fails
if this file differs.

## Retrieval

Did the right section reach Claude? Scored on the top 5 chunks, all that it is sent.
20 of the 25 questions are scored. The rest have no answer in the
handbook, so there is no right section to find.

Question embeddings: voyage-4, recorded 2026-12-27.

| Retriever | recall@5 | MRR@5 |
|---|---|---|
| dense | 20 of 20 | 0.900 |
| bm25 | 16 of 20 | 0.608 |
| hybrid | 20 of 20 | 0.864 |

### Questions some retriever did not rank first

| Case | Gold section | dense | bm25 | hybrid |
|---|---|---|---|---|
| n03 | set-piece-playbook-2026-27#6.1 | 2 | 1 | 1 |
| n04 | code-of-conduct-2026-27#2.1 | 1 | 2 | 1 |
| n06 | media-policy-2026-27#5.3 | 1 | miss | 4 |
| n07 | away-travel-2026-27#5.3 | 1 | miss | 3 |
| n08 | training-ground-rules-2026-27#7.4 | 1 | 3 | 1 |
| n09 | set-piece-playbook-2026-27#5.1 | 2 | 1 | 1 |
| e01 | matchday-ops-2026-27#1.1 | 2 | 2 | 2 |
| e02 | code-of-conduct-2026-27#5.1 | 2 | miss | 5 |
| e03 | code-of-conduct-2025-26#5.1 | 1 | miss | 1 |
| e05 | code-of-conduct-2026-27#5.4 | 1 | 2 | 1 |
| e06 | code-of-conduct-2026-27#3.2 | 1 | 3 | 1 |
| e07 | matchday-ops-2025-26#1.1 | 1 | 2 | 1 |
| a06 | media-policy-2026-27#5.1 | 1 | 2 | 1 |
