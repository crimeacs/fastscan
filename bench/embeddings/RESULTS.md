# Does the structure of real embeddings soften the 1-bit collapse?

No. Real 1-bit embeddings are as hard for five-lane tables as independent bits are. The bits still hold
nearly everything the vectors do, so the loss is in the index and not in the code.

**Data.** 20,000 unique Quora questions (GLUE QQP, validation split), 4,082 pairs that people marked as
duplicates and 6,630 that they marked as different. Embedded by Qwen3-Embedding-0.6B (1,024 numbers) and
EmbeddingGemma-300M (768 numbers, 8-bit weights). There are 200 million pairs.

**Codes.** `1-bit`: signs. `conjunctions`: `encode::from_dense_bits` of the signs. `fly`: `encode::fly_f32`.
Centred means that the mean vector of the corpus was subtracted first.

## Five-lane selectivity, centred 1-bit

| | Qwen3 | Gemma |
|---|---|---|
| Similarity of any two rows | 0.334 | 0.334 |
| Similarity of duplicates | 0.697 | 0.723 |
| Match rate of duplicates over that of all pairs | 44 | 54 |
| The same if each dimension is shuffled over the rows | 47 | 57 |

The fold filter rejects 0% (Qwen3) and 12% (Gemma) of random pairs at a limit of 0.70, and 0% at the limit
that keeps 90% of the duplicates (0.58, 0.59). All 2,048 bits reject 100% there.

## Candidates per question to find 90% of the duplicates (tables needed)

| Code, centred | Qwen3 | Gemma |
|---|---|---|
| 1-bit, 5 lanes | 1,668 (21) | 1,293 (16) |
| conjunctions, 3 lanes | 1,227 (228) | 1,092 (193) |
| fly, 3 lanes | 175 (92) | 149 (80) |
| tables of 16 sampled sign bits | 70 (154) | 54 (116) |
| tables of 20 sampled sign bits | 21 (497) | 18 (379) |
| comparing every pair by its 1-bit code | 2.6 | 2.8 |
| comparing every pair by the full vector | 2.4 | 2.6 |

With five lanes, conjunctions and fly end at 59 to 76% of the duplicates after all 529 tables.
Without centring: 1-bit 3,350 and 3,257; fly 833 and 1,430; 16 sampled bits 367 and 519.

## Telling duplicates from the pairs people marked as different (AUC)

| | Qwen3 | Gemma |
|---|---|---|
| full vector | 0.862 | 0.871 |
| 1-bit | 0.858 | 0.869 |
| conjunctions | 0.849 | 0.860 |
| fly | 0.859 | 0.865 |

## fastscan against comparing every pair

Same codes, same limit, 7 threads, median of 5 runs (`src/bin/baseline.rs`), billions of CPU cycles. Both programs use
fastscan's own count of common bits; neither cost includes encoding (3.0 Gcycles for 20,000 rows of fly).

| Code, centred | Model | Every pair | fastscan `alike` | Pairs `alike` finds |
|---|---|---|---|---|
| 1-bit | Qwen3 | 3.55 | 72.9 | 100% |
| 1-bit | Gemma | 3.84 | 64.0 | 100% |
| fly | Qwen3 | 3.74 | 2.61 | 99.5% |
| fly | Gemma | 3.80 | 2.42 | 99.7% |

So on 1-bit codes fastscan needs 17 to 21 times the cycles of no index at all. On fly codes it needs about a third fewer,
but not once encoding is counted.

The larger study, with FAISS and up to 320,000 rows, is in LARGE.md.

## Limits

- One kind of text, short questions, 20,000 rows. Candidates grow with the number of rows.
- `alike`'s limits were set from the same duplicates that it was scored on. Its costs leave out encoding.
- Fewer candidates cost more tables. Compare codes at a similar number of tables, too.
- Tables were measured without the fold filter. Counts between measured table numbers are interpolated.
- For the two sparse codes, true duplicates make up a good part of all matches, so their ratio to all pairs
  understates how well they avoid unrelated rows. For 1-bit this does not matter.

Raw numbers are in `results/`. To repeat: `questions.py`, `embed_qwen.py`, `embed_gemma.mjs`, `cargo run --release`, `report.py`.

Centring is studied in CENTRE.md.
