# Should fastscan subtract the mean from embeddings?

As an option, yes. As a default, no: it changes what "similar" means, it needs the same mean on both sides of a search,
and on one set of eight it did harm. Costs are billions of CPU cycles (Gcycles), 7 threads. `turn` is the encoder of
`bench/llm/src/turn.rs`. 20,000 rows and single runs unless stated; 80,000-row figures from `big.jsonl` are medians of 3.

## Why it helps

A mean that differs between dimensions turns the same bits on in most rows. For Qwen3 questions one `fly_f32` bit is on in 67% of
rows, and in 16% after centring; two random rows share 0.101 of their bits, and 0.042 after (0.041 is chance).
The pairs that pass the limit change little (29,000 to 27,000). What falls is the work of finding them.
`fly_f32` already cancels a level common to all dimensions, so subtracting that alone changes nothing.

## Search cost at the limit that keeps 90% of the wanted pairs, `turn`

| Vectors | Wanted | As they are | Centred |
|---|---|---|---|
| Questions, Qwen3 | duplicates | 5.3 | 2.7 |
| Questions, Gemma | duplicates | 4.3 | 2.0 |
| Questions and C programs, mixed | duplicates | 33 | 13 |
| Activations of a language model | nearest | 88 | 4.5 (recall 0.87, not 0.90) |
| Token embeddings, Qwen3-Embedding | nearest | 9.0, 8 million pairs pass | 38 million pairs pass, search not run |
| Token embeddings, Ministral 3 8B | nearest | 6.3 | 5.5 |
| Two sets of weights (at 50%) | nearest | 2.9, 2.9 | 2.8, 2.8 |

"Nearest" is by the cosine of the original vectors. Centring keeps 85 to 99% of the nearest neighbours, but 70% for the token
embeddings that it harms.
**At about equal recall** of nearest neighbours (0.88 to 0.93) the saving stays: Qwen3 34 to 4, Gemma 71-79 to 4, activations 90-94 to 5-8.

## Its strategy line must be known

Below a limit of 0.48 `alike` changes from five lanes to three. Centring lowers every similarity, so it can push a search over
that line. At 320,000 rows and 50%, `fly_f32` without centring had a limit of 0.481 and cost 8.5; centred, 0.416 and 36. With
the strategy held fixed (scratch copy of `alike.rs`), centring is always cheaper:

| Rows, kept | Lanes | As they are | Centred | Of the pairs wanted at that limit, found when centred |
|---|---|---|---|---|
| 80,000, 25% | 5 | 0.75 | 0.54 | 99% |
| 80,000, 50% | 5 | 1.11 | 0.52 | 91% |
| 80,000, 70% | 5 | 1.11 | 0.62 | 83% |
| 80,000, 90% | 5 | 3.0 | 0.83 | 72% |
| 320,000, 50% | 5 | 8.3 | 3.1 | 95% |
| 80,000, 25% | 3 | 2.7 | 1.3 | 100% |
| 80,000, 50% | 3 | 14.9 | 2.7 | 100% |
| 80,000, 70% | 3 | 22.9 | 6.8 | 100% |
| 80,000, 90% | 3 | 139 | 50 | 99.8% |
| 320,000, 50% | 3 | 220 | 27 | 100% |

(`turn`, single runs.) At a limit of 0.41 five lanes cost 3.1 against 27 and miss 5%. So the line is worth choosing by the recall
that the user wants, and not by a constant.

## How many rows the mean needs

100 rows are close and 1,000 are as good as all of them, wherever centring helped. 10 to 30 rows are not enough.
Computing the mean of 20,000 rows takes 0.01 to 0.05 Gcycles.

## A wrong mean

Questions, duplicates at 90%, `turn`; 5.3 without centring, 2.7 with the right mean.

| Mean | Search | Pairs that pass |
|---|---|---|
| of C programs, for all rows | 5.6 | 33,000 |
| each half by its own mean, same topic | 2.7 | 29,000 |
| half the rows centred, half not | 8.9 | 38,000 |
| right mean for one half, that of C programs for the other | 22 | 310,000 |

So a query must use the mean of the corpus, stored with it, and a limit chosen before centring is wrong after it (0.33 becomes 0.26).

## Other changes

- Dividing each dimension by its spread: slower without centring, no clear gain with it; activations fall to 0.73 recall.
- Removing the strongest 1 to 16 directions as well: helps only the mixed set (13 to 4), where they are the topic.
- The 8 largest dimensions of the mean: enough for the activations (they hold 90% of it), useless for text.

## The encoder matters more

`turn` finds duplicates as well as `fly_f32` and costs about 14,000 cycles a row against 150,000. Drawing `fly_f32`'s random dimensions once and not for every
row gives the same bits for about 37,000. Search and encoding together, 80,000 rows, centred:

| Duplicates kept | fastscan, `turn` | FAISS IVF, 1-bit |
|---|---|---|
| 50% | 4.0 | 9.6 |
| 90% | 51 | 10.1 |

At 320,000 rows and 50%: about 35 (one run) against 55.

## Limits

Two text models, one kind of labelled text, one machine. No vectors of images or sound. The mixed set scores only the questions.
FAISS was not tuned. The five-lane results come from a changed copy of fastscan; nothing in `src/` was changed.

To repeat: `embed_qwen.py`, `centre_data.py`, `src/bin/centre.rs`.
