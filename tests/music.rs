//! Exercise the installed CLI with generated signals and a separate catalogue per test.
#![cfg(feature = "music")]
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("fastscan-music-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_fastscan"))
            .current_dir(&self.0)
            .env("FASTSCAN_MUSIC_DB", self.0.join("test.osz"))
            .arg("music")
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> String {
        let result = self.run(args);
        assert!(result.status.success(), "{result:?}");
        String::from_utf8(result.stdout).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Short bursts at unrelated frequencies yield reproducible spectral landmarks.
fn signal(mut seed: u32) -> Vec<i16> {
    let mut samples = vec![0i16; 20 * 8000];
    for window in samples.chunks_mut(2000) {
        for _ in 0..3 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = 200. + (seed >> 8) as f32 * 3000. / 16777216.;
            for (i, v) in window.iter_mut().enumerate() {
                *v += (6000.
                    * (std::f32::consts::TAU * f * i as f32 / 8000.).sin()
                    * (1. - i as f32 / 2000.)) as i16;
            }
        }
    }
    samples
}
fn wav(path: &Path, x: &[i16]) {
    let bytes = 2 * x.len() as u32;
    let mut data = b"RIFF".to_vec();
    data.extend((bytes + 36).to_le_bytes());
    data.extend(b"WAVEfmt ");
    for v in [16u32, 0x10001, 8000, 16000, 0x100002] {
        data.extend(v.to_le_bytes())
    }
    data.extend(b"data");
    data.extend(bytes.to_le_bytes());
    data.extend(x.iter().flat_map(|s| s.to_le_bytes()));
    fs::write(path, data).unwrap()
}

#[test]
fn round_trip_clip_offset_rejection_and_tie() {
    let f = Fixture::new("roundtrip");
    let dir = f.0.join("library");
    fs::create_dir(&dir).unwrap();
    let x = signal(7);
    wav(&dir.join("target.wav"), &x);
    wav(&dir.join("another.WAV"), &signal(42));
    wav(&f.0.join("clip.wav"), &x[41_600..121_600]);
    wav(&f.0.join("unknown.wav"), &signal(22));
    wav(&f.0.join("silence.wav"), &[0; 8000]);
    assert!(f.ok(&["add", "library"]).contains("2 added"));
    assert!(f.ok(&["add", "library"]).contains("0 added"));
    assert_eq!(f.ok(&["list"]).lines().count(), 2);
    let result = f.ok(&["what", "clip.wav"]);
    assert!(result.contains("target  (at 0:05"), "{result}");
    for file in ["unknown.wav", "silence.wav"] {
        assert!(f.ok(&["what", file]).contains("not in the catalogue"))
    }
    wav(&dir.join("copy.wav"), &x);
    assert!(f.ok(&["add", "library"]).contains("1 added"));
    assert!(f.ok(&["what", "clip.wav"]).contains("not in the catalogue"));
}
#[test]
fn invalid_input_does_not_overwrite_a_catalogue() {
    let f = Fixture::new("errors");
    assert!(f.ok(&["--help"]).contains("fastscan music"));
    for args in [&["add"][..], &["list"], &["serve", "65536"], &["invalid"]] {
        assert_eq!(f.run(args).status.code(), Some(2));
    }
    let db = f.0.join("test.osz");
    fs::write(f.0.join("bad.wav"), b"invalid").unwrap();
    assert!(!f.run(&["add", "bad.wav"]).status.success());
    assert!(!db.exists());
    for invalid in [b"OSZ2".as_slice(), b"OSZ1", b"unrelated file"] {
        fs::write(&db, invalid).unwrap();
        assert!(!f.run(&["add", "bad.wav"]).status.success());
        assert_eq!(fs::read(&db).unwrap(), invalid);
    }
}
