//! OSZ2 stores tags, source paths and peak pairs. Build the inverted index only for searches.
use std::{fs, io, path::Path};
const KEYS: usize = 1 << 22;
#[derive(Clone, Default, Debug)]
pub struct Track {
    pub title: String,
    pub artist: String,
    pub path: String,
    pub secs: f32,
    pub keys: Vec<(u32, u32)>,
}

fn valid(tracks: &[Track]) -> bool {
    tracks.len() <= 1 << 20
        && tracks.iter().map(|t| t.keys.len() as u64).sum::<u64>() <= u32::MAX as u64
        && tracks.iter().all(|t| {
            t.secs.is_finite()
                && t.secs >= 0.
                && t.keys
                    .iter()
                    .all(|k| (k.0 as usize) < KEYS && k.1 < 3 << 20)
        })
}
pub fn save(path: &Path, tracks: &[Track]) -> io::Result<()> {
    if !valid(tracks) {
        return Err(io::Error::other("catalogue exceeds OSZ2 limits"));
    }
    let mut o = b"OSZ2".to_vec();
    for v in [1024, 3, 8, 14, 3, 3, tracks.len()] {
        o.extend((v as u32).to_le_bytes())
    }
    for t in tracks {
        for s in [&t.title, &t.artist, &t.path] {
            o.extend((s.len() as u32).to_le_bytes());
            o.extend(s.as_bytes());
        }
        o.extend(t.secs.to_le_bytes());
        o.extend((t.keys.len() as u32).to_le_bytes());
        for k in &t.keys {
            o.extend(k.0.to_le_bytes());
            o.extend(k.1.to_le_bytes());
        }
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut f = fs::File::create_new(&tmp)?;
    std::io::Write::write_all(&mut f, &o)?;
    f.sync_all()?;
    drop(f);
    fs::rename(tmp, path)
}
pub fn load(path: &Path) -> Result<Vec<Track>, String> {
    let d = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{} is not a catalogue, or is cut short", path.display());
    if d.get(..4) != Some(b"OSZ2") {
        return Err(bad());
    }
    let mut o = 4usize;
    let mut take = |n: usize| {
        let r = d.get(o..o.checked_add(n)?)?;
        o += n;
        Some(r)
    };
    let mut read = || -> Option<Vec<Track>> {
        macro_rules! u {
            () => {
                u32::from_le_bytes(take(4)?.try_into().ok()?)
            };
        }
        for expected in [1024, 3, 8, 14, 3, 3] {
            if u!() != expected {
                return None;
            }
        }
        let n = u!();
        let mut ts = vec![];
        for _ in 0..n {
            let mut s = || {
                Some(
                    String::from_utf8_lossy({
                        let n = u!() as usize;
                        take(n)?
                    })
                    .into_owned(),
                )
            };
            let (title, artist, path) = (s()?, s()?, s()?);
            let secs = f32::from_bits(u!());
            let m = u!() as usize;
            let keys: Vec<_> = take(m.checked_mul(8)?)?
                .chunks_exact(8)
                .map(|c| {
                    (
                        u32::from_le_bytes(c[..4].try_into().unwrap()),
                        u32::from_le_bytes(c[4..].try_into().unwrap()),
                    )
                })
                .collect();
            ts.push(Track {
                title,
                artist,
                path,
                secs,
                keys,
            });
        }
        valid(&ts).then_some(ts)
    };
    let ts = read().ok_or_else(bad)?;
    if o != d.len() {
        return Err(bad());
    }
    Ok(ts)
}
