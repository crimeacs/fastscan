# fastscan

FAST's fingerprinting and similarity search in dependency-free Rust with no `unsafe`.

    cargo test --release
    cargo run --release -- search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]
    cargo run --release -- fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS

`search` writes the format that `postprocessing/parse_results.py` reads. Use a different SEED for each channel.

With LEAST, every candidate is compared exactly: only pairs sharing at least LEAST set bits are written, and
that number replaces the votes. 80 tables, 3 hashes and 2 votes found 99% of pairs with Jaccard >= 0.4 at 75,000
fingerprints. Use 200, 4 and 2 at 670,000.

## What makes it faster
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
