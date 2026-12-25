# Search, prediction and meaning, on 320,000 questions

Quora questions (GLUE QQP, training split), embedded by Qwen3-Embedding-0.6B, centred. 102,538 pairs that people
marked as duplicates; 8,000 more questions were held out of the corpus. Limits were set on the first 20,000 rows and
scored on the others. 7 threads, median of 3 runs (every pair: 1). Costs are billions of CPU cycles of the process, over all threads.
Compare methods by cycles; instructions (in `results/cycles`) only compare runs of one method.

## 1. Search: the limit decides

Gcycles for all pairs within a limit that keeps this part of the duplicates. 80,000 rows. Encoding is separate, below.

| Duplicates kept | fastscan, fly | FAISS IVF, 1-bit, 8 lists probed | every pair |
|---|---|---|---|
| 90% | 53.6 | 9.9 | 66.6 |
| 80% | 22.5 | 10.0 | |
| 65% | 5.0 | 9.3 | |
| 50% | 2.9 | 9.4 | 63.6 |
| 25% | 1.5 | 9.4 | 68.3 |

| Rows, 50% kept | fastscan, fly | FAISS IVF, 1-bit |
|---|---|---|
| 20,000 | 0.40 | 2.2 |
| 40,000 | 1.04 | 4.7 |
| 80,000 | 2.9 | 9.4 |
| 160,000 | 9.8 | 21.7 |
| 320,000 | 37.7 | 54.4 |

At 90% and 160,000 rows: fastscan 232, FAISS 22, every pair 278. The last doubling costs fastscan 3.8 times as many cycles
and FAISS 2.5 times, so by that trend FAISS would pass it, at 50%, somewhere past 320,000 rows (not measured).

**Encoding** costs 150,000 cycles a row for `fly_f32`, 48,000 for conjunctions and 2,600 for 1-bit. For 80,000 rows that is
12.0 Gcycles for fly, four times the search at 50%. With it fastscan needs 15.0 and FAISS 9.6, so FAISS wins at every limit
in the first table. A cheaper encoder (`bench/llm/src/turn.rs`) is tried in CENTRE.md.

Raw 1-bit in fastscan: 364 Gcycles at 40,000 rows and 90%, against 14.9 for every pair. FAISS was not tuned; letting its idle
threads spin made no difference (9.4 and 9.4).

## 2. Prediction: a small gain in a simple model, a loss in a language model

The first half of an unseen question finds 8 corpus questions. Do they help to predict the second half?

| Word model (6,000 questions), found by | Bits per word | Saved |
|---|---|---|
| nothing, or random questions | 6.242 | 0 |
| fly | 6.091 | 0.150 [0.141, 0.163] |
| full vectors | 6.072 | 0.169 [0.157, 0.181] |

With a near copy in the corpus (cosine 0.85 or more) fly saves 0.23, without one (below 0.7) 0.10.
Whole questions: 91.4 bits alone. Naming the nearest question costs 18.3 bits and pays off for 25% of them; 90.1 bits in all.

A 1.7B language model shown the 8 questions first (240 questions, bits per token): nothing 6.53, random questions 6.19,
fly 6.79, full vectors 6.72. So similar questions were worse than random ones by 0.60 [0.33, 0.87]. A likely reason, not
proven: half a question finds short questions (8 words, against 11.5), so the model expects an early end. The model was
also tuned for another task (query expansion) and has 4-bit weights.

## 3. Meaning: only the learned code has any

Correlation of a bit with its best single word, chosen on 40,000 questions and tested on 8,000 others.

| Code | Median | Bits above 0.3 | Bits above 0.5 |
|---|---|---|---|
| 1-bit | 0.11 | 0.1% | 0% |
| conjunctions | 0.08 | 0% | 0% |
| fly | 0.10 | 0% | 0% |
| 64 strongest of 2,048 random directions | 0.10 | 0% | 0% |
| learned: 64 of 2,048 features (autoencoder) | 0.20 | 31% | 7.6% |
| learned, rows shuffled | 0.00 | 0% | 0% |

The learned code keeps 86% of the variance of unseen questions. It costs search: at 90% of the duplicates it lets through 763,000
pairs at 80,000 rows (random directions 441,000, fly 308,000), and at 50% fastscan needs 23.5 Gcycles
(random directions 14.3, fly 2.9).
A word is a crude stand-in for meaning. Most learned features have no such word, and those read by eye were often unclear.
No people were asked.

To repeat: `large.py`, `embed_large.py`, `codes`, `sae.py`, `interpret.py`, `predict.py`, `lm.mjs`, `scale`, `faiss_scale.py`.
