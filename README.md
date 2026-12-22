# fastscan

FAST's fingerprinting and similarity search in dependency-free Rust. `unsafe` is limited to the NEON kernels in
`src/simd.rs`, which have portable twins.

    cargo test --release
    cargo run --release -- pairs IN.fp OUT_PREFIX LEAST NEAR THREADS
    cargo run --release -- search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]
    cargo run --release -- fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS

Both searches write the format that `postprocessing/parse_results.py` reads.

`pairs` is the fast one. It finds pairs of 2,048-bit fingerprints, at least NEAR apart, that share at least LEAST
set bits, and writes that number as the similarity. Every pair is exact, and about 99% are found or more.

- Keep fingerprints in time order. It follows matches along time, and found only 93% on shuffled rows.
- Isolated matches, without another one beside them, are missed more often: 1 to 3%.
- Thousands of nearly equal fingerprints in a row, as from a dead sensor, all match each other: 10,000 of them
  give 50 million pairs.

`search` is FAST's own method, with votes. Use a different SEED for each channel.

With LEAST, every candidate is compared exactly: only pairs sharing at least LEAST set bits are written, and
that number replaces the votes. 80 tables, 3 hashes and 2 votes found 99% of pairs with Jaccard >= 0.4 at 75,000
fingerprints. Use 200, 4 and 2 at 670,000.

## What makes `pairs` faster
- Tables join five short min-hash ranks, and hold only rows whose ranks are small, which agree far more often.
- All rows go through the first tables. Only those that met a similar row there go through the others.
- Bucket mates are compared by 512-bit XOR folds first.
- Similar windows come in chains, so each match found leads to its neighbours in time.

## What makes `search` faster
- The Haar transform runs once. The original repeats it for the MAD pass.
- Each spectrogram column is resized once, not once per overlapping window.
- Hashing stores each bit's rank in a permutation, cut off at 255, so a min-hash or max-hash is a minimum of
  bytes. Rows are batched so that the tables stay in L1. The rare lane that reaches 255 is resolved exactly.
- Keys of up to four hashes are 32 bits. Each table is grouped by two counting sorts that stay in L1 and one
  insertion pass, without data-dependent branches for run lengths.
- Votes are counted in bytes. Each query uses a new base value, so the counters are rarely cleared.
- Exact comparison first uses 1,024-bit XOR-folded sketches, whose distance never exceeds the real one.

## Speed target
`join::join` finds at least 99% of the pairs that share 115 or more bits. `eval/judge.sh .` scores it on 673,148
real fingerprints, against complete ground truth computed separately on the GPU. Data and the reference build live
in `~/.cache/fastscan`.

## Measuring
`bench/` is a separate crate (macOS on Apple silicon only; it uses `unsafe`). It reads real cycle and
instruction counts through `proc_pid_rusage`, without root.

    cd bench
    cargo run --release -- calibrate                                    # checks the counter
    cargo run --release -- phases IN.fp TABLES HASHES THREADS REPS      # cycles per phase
    cargo run --release -- kernels IN.fp                                # inner loops with data in L1
    cargo run --release -- exact IN.fp LEAST THREADS REPS TRUTH         # every pair sharing >= LEAST bits
    cargo run --release -- join IN.fp TRUTH LEAST THREADS REPS T,K,V... # time and recall, pairs verified

With 200 bits set, Jaccard >= 0.4 is LEAST 115, and >= 0.3 is LEAST 93.

## Not supported
Traces with gaps, miniSEED, timestamp files, sampled MAD (`mad_sampling_rate` < 1), partitions,
`--noise_freq`, `--filter_file`, and lengths that aren't powers of two. MAD covers the whole trace.
