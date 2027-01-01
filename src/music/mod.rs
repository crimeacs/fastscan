//! Local music recognition in the Fastscan CLI.
mod audio;
mod catalogue;
mod engine;
use audio::{RATE, decode_audio};
use catalogue::Track;
use engine::{Best, Songs, fingerprint};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

const HELP: &str = "Identify a recording against your own music folder.

  fastscan music add FOLDER|FILE...   index recordings, skipping known paths
  fastscan music what FILE...         search up to 10 seconds from the middle
  fastscan music list                 show the indexed tracks
  fastscan music serve [PORT] [CLIP]  browser microphone and file search on localhost:4747
  fastscan music licenses             show dependency notices

Set FASTSCAN_MUSIC_DB to override ~/.fastscan-music.osz.";

struct Library {
    tracks: Vec<Track>,
    index: Songs,
}
impl Library {
    fn identify(&self, x: &[f32], rate: u32) -> Option<Best> {
        self.index.identify(x, rate)
    }
}
const KINDS: [&str; 9] = [
    "mp3", "m4a", "mp4", "aac", "flac", "ogg", "wav", "aif", "aiff",
];

fn walk(p: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if p.is_dir() {
        let mut v: Vec<_> = fs::read_dir(p)?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<_>>()?;
        v.sort();
        for q in v {
            if !q.is_symlink() {
                walk(&q, out)?
            }
        }
    } else if p
        .extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| KINDS.contains(&x.to_lowercase().as_str()))
    {
        out.push(p.to_path_buf())
    }
    Ok(())
}
fn clock(s: f32) -> String {
    let s = s.max(0.0) as u32;
    format!("{}:{:02}", s / 60, s % 60)
}
fn name(t: &Track) -> String {
    if t.artist.is_empty() {
        t.title.clone()
    } else {
        format!("{} by {}", t.title, t.artist)
    }
}
fn say(c: &Library, h: Option<Best>) -> String {
    match h {
        Some(h) => format!(
            "{}  (at {}, {:.0} match score)",
            name(&c.tracks[h.track]),
            clock(h.at),
            h.score
        ),
        None => "not in the catalogue, or too noisy".into(),
    }
}

fn add(file: &Path, args: &[String]) -> Result<(), String> {
    let mut tracks = if file.try_exists().map_err(|e| e.to_string())? {
        catalogue::load(file)?
    } else {
        vec![]
    };
    let mut found = vec![];
    for a in args {
        let p = fs::canonicalize(a).map_err(|e| format!("{a}: {e}"))?;
        walk(&p, &mut found).map_err(|e| format!("{a}: {e}"))?;
    }
    found.sort();
    found.dedup();
    let have: std::collections::HashSet<&str> = tracks.iter().map(|t| t.path.as_str()).collect();
    let new: Vec<_> = found
        .iter()
        .filter(|p| !have.contains(p.to_string_lossy().as_ref()))
        .collect();
    let done: Vec<Track> = new
        .iter()
        .filter_map(|f| match decode_audio(f) {
            Ok((x, title, artist)) => Some(Track {
                title: title
                    .unwrap_or_else(|| f.file_stem().unwrap_or_default().to_string_lossy().into()),
                artist: artist.unwrap_or_default(),
                path: f.to_string_lossy().into(),
                secs: x.len() as f32 / RATE as f32,
                keys: fingerprint(&x),
            }),
            Err(e) => {
                eprintln!("skipped {}: {e}", f.display());
                None
            }
        })
        .collect();
    if done.is_empty() && !new.is_empty() {
        return Err("no readable audio files".into());
    }
    if found.is_empty() {
        return Err("no supported audio files".into());
    }
    let added = done.len();
    if added > 0 {
        tracks.extend(done);
        catalogue::save(file, &tracks).map_err(|e| e.to_string())?
    }
    println!(
        "{added} added, {} already indexed, {} total in {}",
        found.len() - new.len(),
        tracks.len(),
        file.display()
    );
    Ok(())
}
fn js(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            c if (c as u32) < 32 => o += &format!("\\u{:04x}", c as u32),
            c => o.push(c),
        }
    }
    o + "\""
}
fn answer(cat: &Library, x: &[f32], rate: u32) -> String {
    let t = std::time::Instant::now();
    match cat.identify(x, rate) {
        Some(h) => {
            let k = &cat.tracks[h.track];
            format!(
                r#"{{"title":{},"artist":{},"at":{:.2},"secs":{:.1},"score":{:.1},"ms":{:.1}}}"#,
                js(&k.title),
                js(&k.artist),
                h.at.max(0.),
                k.secs,
                h.score,
                t.elapsed().as_secs_f32() * 1000.
            )
        }
        None => "null".into(),
    }
}
fn serve(cat: &Library, port: u16, sample: Option<&String>) -> Result<(), String> {
    let demo = sample
        .map(|f| decode_audio(Path::new(f)).map(|v| v.0))
        .transpose()?;
    let s =
        tiny_http::Server::http(("127.0.0.1", port)).map_err(|e| format!("port {port}: {e}"))?;
    println!(
        "open http://localhost:{port}   ({} songs)",
        cat.tracks.len()
    );
    let hosts = [format!("localhost:{port}"), format!("127.0.0.1:{port}")];
    for mut r in s.incoming_requests() {
        let header = |name: &'static str| {
            r.headers()
                .iter()
                .find(|h| h.field.equiv(name))
                .map(|h| h.value.as_str())
        };
        if !hosts.iter().any(|h| Some(h.as_str()) == header("Host"))
            || header("Origin")
                .is_some_and(|origin| !hosts.iter().any(|h| origin == format!("http://{h}")))
        {
            let _ = r.respond(tiny_http::Response::empty(403));
            continue;
        }
        let url = r.url().to_string();
        let head = |k: &str, v: &str| tiny_http::Header::from_bytes(k, v).unwrap();
        let (code, kind, body) = if url == "/" {
            (
                200,
                "text/html; charset=utf-8",
                include_str!("app.html")
                    .replace("{{DEMO}}", if demo.is_some() { "" } else { "hidden" })
                    .replace("{{SONGS}}", &cat.tracks.len().to_string()),
            )
        } else if url == "/sample"
            && let Some(x) = &demo
        {
            (
                200,
                "application/json",
                answer(cat, &x[..x.len().min(10 * RATE as usize)], RATE),
            )
        } else if r.method() == &tiny_http::Method::Post
            && let Some(rate) = url
                .strip_prefix("/identify?rate=")
                .and_then(|x| x.parse::<u32>().ok())
                .filter(|r| (8000..=192_000).contains(r))
        {
            let mut b = vec![];
            let cap = rate as u64 * 4 * 15; // 15 s of sound is plenty
            if r.as_reader().take(cap + 1).read_to_end(&mut b).is_err()
                || b.is_empty()
                || b.len() as u64 > cap
                || b.len() % 4 != 0
            {
                let _ = r.respond(tiny_http::Response::empty(400));
                continue;
            }
            let x: Vec<f32> = b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .map(|v| {
                    if v.is_finite() {
                        v.clamp(-8.0, 8.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            (200, "application/json", answer(cat, &x, rate))
        } else {
            (404, "text/plain", "nothing here".into())
        };
        let _ = r.respond(
            tiny_http::Response::from_string(body)
                .with_status_code(code)
                .with_header(head("Cache-Control", "no-store"))
                .with_header(head("X-Frame-Options", "DENY"))
                .with_header(head("Content-Type", kind)),
        );
    }
    Ok(())
}

pub fn run(a: &[String]) -> Result<(), String> {
    let command = a.first().map(String::as_str);
    if matches!(command, None | Some("help" | "-h" | "--help")) {
        println!("{HELP}");
        return Ok(());
    }
    if command == Some("licenses") && a.len() == 1 {
        print!(
            "{}{}",
            include_str!("NOTICES.txt"),
            include_str!("../../LICENSE")
        );
        return Ok(());
    }
    let file = std::env::var_os("FASTSCAN_MUSIC_DB")
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|p| p.join(".fastscan-music.osz")))
        .ok_or("set FASTSCAN_MUSIC_DB to a catalogue path")?;
    let load = || {
        catalogue::load(&file)
            .map_err(|e| format!("{e}\nIndex a folder with fastscan music add FOLDER"))
    };
    let open = || {
        let tracks = load()?;
        Ok::<_, String>(Library {
            index: Songs::new(&tracks),
            tracks,
        })
    };
    match command {
        Some("add") if a.len() > 1 => add(&file, &a[1..]),
        Some("what") if a.len() > 1 => {
            let c = open()?;
            for f in &a[1..] {
                let (x, ..) = decode_audio(Path::new(f)).map_err(|e| format!("{f}: {e}"))?;
                let n = 10 * RATE as usize;
                let start = x.len().saturating_sub(n) / 2;
                println!(
                    "{f}: {}",
                    say(&c, c.identify(&x[start..(start + n).min(x.len())], RATE))
                );
            }
            Ok(())
        }
        Some("list") if a.len() == 1 => {
            for t in load()? {
                println!("{}  {}", clock(t.secs), name(&t))
            }
            Ok(())
        }
        Some("serve") if a.len() <= 3 => {
            let port = a.get(1).map_or(Ok(4747), |p| {
                p.parse::<u16>()
                    .ok()
                    .filter(|&v| v != 0)
                    .ok_or_else(|| format!("invalid port {p}"))
            })?;
            serve(&open()?, port, a.get(2))
        }
        _ => Err(HELP.into()),
    }
}
