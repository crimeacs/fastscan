# The fastscan film

`fastscan-film.mp4` is a 2-minute explainer, 1920 × 1080 at 60 frames a second. It uses only tools that macOS, Node and Chrome provide.

```sh
node score.mjs score.wav
node render.mjs film frames 60 1920
swiftc -O encode.swift -o encode && ./encode frames 60 score.wav fastscan-film.mp4
```

To preview without rendering, open `film.html#play` with `score.wav` beside it. `node render.mjs sheet OUT.png 12,34.5,70` draws stills.

## Where the numbers come from

Measured on 23 December 2026 on an Apple M5 Max with 18 threads. Another program was running, so times vary by some 20%.

| On screen | Source |
|---|---|
| 281 trillion pairs, 39.6 million windows, 29 seconds | `fastscan mars`: 34.54 + 100.54 + 145.70 trillion pairs in 4.29 + 11.93 + 13.18 s. The paper's 1.02 quadrillion counts all 70.8 million cached windows, but the two larger bands are joined at every second window. |
| 28 hours | Extrapolated from the brute-force rate below |
| 45 billion pairs, 9.5 million meet, 54 thousand pass the fold, 3,134 matches | An instrumented copy of `join::join` on 300,000 windows of the 1.45–3.45 Hz band from row 5,000,000, `least` 116, `near` 8. 54 thousand is after the first half of the fold, 14,674 after all of it. |
| 0.013 s, 16.4 s, 1,200× | The same windows: best of 7 joins (13.4 ms), against one run of `simd::shared` on every pair (16.36 s) |
| 97% found, none wrong | 3,134 of 3,227. Two other slices gave 95.3% and 97.4%, and 1 million windows gave 94.8% at 5,555×. No false pairs in any. |
| 169 and 21 of 200 bits, the addresses, the growing match | Real fingerprints of MQS events T0207a and T0903a and of a random window, and table 32 of the real tables |
| 1 in 2 million | Similarity 21/379 to the fifth power |
| 65 patterns, 613 days of silence | `fastscan mars`, family 7 |
| Code, text, whale song, molecules | The benchmarks in the main README, not measured again |

The strips under "Try it next on" are drawings, not data. Nobody has run fastscan on those yet.
The quick bangs in the soundtrack are the Mars recordings, 60 to 90 times faster.
