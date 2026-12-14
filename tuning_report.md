# Retrieval tuning report

70 test questions (56 covered by the KB, 14 gaps or off-topic). Reranker: on (ms-marco-MiniLM-L-12-v2). Average search time 160 ms per question.

## Ranking (no threshold)

- Right article first: 98%
- Right article in the top 3: 98%
- Mean reciprocal rank: 0.98

## Confidence bar

Score spread on `rerank`: right article: lowest 0.00, 10th percentile 0.88, median 1.00  |  best wrong match on gap/off-topic questions: median 0.01, highest 1.00

Best bar = highest net value: +1 per right answer, -1 per wrong article, -2 per article shown for a question the KB does not cover. Misses still show a dashed "Possible match" on the agent screen, so they cost less than wrong fixes.

| Bar | In-KB answered correctly | Wrong article shown | Missed (nothing shown) | Gaps/off-topic correctly empty | Net |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 54/56 | 0 | 2 | 10/14 | 46 |
| 0.1 | 54/56 | 0 | 2 | 10/14 | 46 |
| 0.15 | 54/56 | 0 | 2 | 12/14 | 50 |
| 0.2 | 54/56 | 0 | 2 | 12/14 | 50 |
| 0.25 **(best)** | 54/56 | 0 | 2 | 12/14 | 50 |
| 0.3 (current) | 53/56 | 0 | 3 | 12/14 | 49 |
| 0.35 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.4 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.45 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.5 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.55 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.6 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.65 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.7 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.75 | 52/56 | 0 | 4 | 12/14 | 48 |
| 0.8 | 51/56 | 0 | 5 | 12/14 | 47 |
| 0.85 | 50/56 | 0 | 6 | 12/14 | 46 |
| 0.9 | 48/56 | 0 | 8 | 12/14 | 44 |

**Current bar 0.3:** 53/56 answered correctly, 2/14 gap/off-topic questions wrongly given an article.
**Recommended:** `MIN_RERANK = 0.25` — 54/56 answered correctly, 2/14 wrongly given an article.

## Questions that go wrong at the recommended bar

- **missed** (symptom): "My computer fan goes crazy and everything freezes right after I sign in" — top was KB00003 (rerank 0.00); right article not in candidates
- **missed** (symptom): "My laptop keeps dropping off the office Wi-Fi but my coworkers are fine" — top was KB00025 (rerank 0.00); KB00025 scored 0.00
- **false accept** (gap): "Integration Gateway returns 429 Too Many Requests" — showed KB00002 (rerank 1.00)
- **false accept** (gap): "API calls are being rate limited by the downstream system" — showed KB00002 (rerank 0.91)
