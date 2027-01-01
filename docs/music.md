# Identify a recording in your own folder

Fastscan Music finds a particular recording and the approximate time where a short clip begins.
It works offline after installation. You supply the reference recordings. There is no bundled
music, remote lookup or account.

## First search

From a checkout with Rust 1.88 or later, run the following to install the command on your PATH.
For a local build without installation, see the [README](../README.md#local-music-recognition).

```sh
cargo install --path . --locked --features music
fastscan music add "/path/to/album"
fastscan music list
fastscan music what clip.wav
fastscan music serve
```

Open [localhost:4747](http://localhost:4747). Choose a file, or tap the record and allow microphone
access. Listening checks once per second from three seconds to ten and stops on a match. Press
the record again to cancel. The last five matches stay in the tab until cleared or reloaded.
Stop the server with Ctrl-C.

To demonstrate a known example without microphone access, run
`fastscan music serve 4747 clip.wav`. **Try sample clip** searches its first ten seconds.
The file picker and `what` take up to ten seconds from the middle of each file. The offset
refers to the beginning of the searched portion. A match score measures weighted evidence and
has no percentage interpretation.

## Catalogue and privacy

- `add` accepts multiple files and directories. It searches subdirectories, skips nested symlinks
  and ignores paths already indexed. Different encodings of the same master can produce ties.
- The decoder supports MP3, WAV, FLAC, AIFF, Ogg Vorbis and selected AAC and ALAC files.
  Support depends on codec and container. The file picker uses the browser's own decoder.
- The default catalogue is `~/.fastscan-music.osz`. Set `FASTSCAN_MUSIC_DB` to a different file
  in an existing folder for a second library or a fresh index after moving or replacing recordings.
  Use one writer at a time. Restart the server after adding tracks.
- The catalogue holds paths, tags, durations and fingerprint pairs. Keep it private. OSZ2
  catalogues from the earlier local prototype work directly. For OSZ1, reindex the original
  folder into a new file. Fastscan rejects other formats.
- The server binds to 127.0.0.1. The browser sends the selected samples only to that server.
  The interface loads without external scripts, fonts or analytics.
- Run `fastscan music licenses` for the optional dependencies and source links.

## Matching and limits

This command has a dedicated recording matcher. The existing `fastscan discover` command
looks for repetitions within a signal. Music queries instead need to line up a short recording
with one of many references.

The matcher resamples to 8 kHz mono, finds peaks relative to their local spectral background,
and pairs nearby peaks into 22-bit keys. Each occurrence carries a track ID and time.
Queries use four frame alignments and also probe neighboring keys. Distinct keys vote for
a track and offset, with extra weight for rare keys. Weak matches and close ties are declined.
The design draws on [Wang's landmark method](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf)
and [audfprint](https://github.com/dpwe/audfprint).

Expect the best results on the same recording at its original speed. Covers, speed changes,
loud background noise and nearly identical versions can all cause misses. A decline cannot
distinguish an absent song from a poor recording. The index is held in memory, and a file is
decoded in full. Start with an album or a small collection. Large archives and long continuous
recordings can consume substantial memory.

## Check the implementation

```sh
cargo test --locked --features music --test music
```

The tests synthesize short signals locally, check offset recovery, reject silence and unrelated
audio, exercise ambiguous duplicates and verify that damaged catalogues are preserved.
They require no network, audio device or third-party recordings after dependencies are installed.
