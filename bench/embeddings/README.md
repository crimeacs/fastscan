# fastscan on real embeddings

- `RESULTS.md`: 1-bit codes are as hard for five-lane tables as independent bits; the codes keep the information, the index fails.
- `LARGE.md`: up to 320,000 questions, against FAISS and every pair; prediction and meaning.
- `CENTRE.md`: subtracting the mean, and a cheaper encoder. It became `encode::Dense` in `src/encode.rs`, with the mean optional.
- `archive_prep.py`, `src/bin/archive.rs`, `archive_faiss.py`: 97,424 sound windows; results in `results/archive`, written up in `../segmentation/field/FIELD.md`.

In short: fastscan is ahead for close matches, FAISS for loose ones, and on sound vectors they are about level. Count encoding in every cost.
