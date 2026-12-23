//! Quantitative Market Analysis, 1,152-Strategy Walk-Forward + Sealed-Lockbox Alpha Campaign,
//! and Live `fastscan::alike::Index` Paper-Trading Signal Engine.

pub mod coinbase;
pub mod data;
pub mod export;
pub mod features;
pub mod live;
pub mod nano_index;
pub mod tournament;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;

/// Runs the `fastscan quant` CLI workflow.
/// By default (or with `--research-only`), keeps the 18-month Sealed Lockbox (`2025-06 .. 2026-11`) strictly untouched!
/// Pass `--unlock-lockbox` ONLY to evaluate frozen finalist strategies & meta-portfolio on the untouched lockbox.
pub fn run_quant_cli(args: &[String]) {
    let mut cache_dir = "data/quant".to_string();
    let mut viz_dir = "viz".to_string();
    let mut threads = 0usize;
    let mut serve_port: Option<u16> = None;
    let mut unlock_lockbox = false;

    let mut pos_idx = 0usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--unlock-lockbox" => {
                unlock_lockbox = true;
            }
            "--research-only" => {
                unlock_lockbox = false;
            }
            "--serve" => {
                let port = args
                    .get(i + 1)
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(7890);
                serve_port = Some(port);
                if args
                    .get(i + 1)
                    .and_then(|s| s.parse::<u16>().ok())
                    .is_some()
                {
                    i += 2;
                    continue;
                }
            }
            "--threads" | "-t" => {
                if let Some(t) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    threads = t;
                    i += 2;
                    continue;
                }
            }
            s if !s.starts_with('-') => {
                match pos_idx {
                    0 => cache_dir = s.to_string(),
                    1 => viz_dir = s.to_string(),
                    2 => threads = s.parse::<usize>().unwrap_or(0),
                    _ => {}
                }
                pos_idx += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let cpath = Path::new(&cache_dir);
    let univ = data::MarketUniverse::load_or_fetch(cpath).unwrap_or_else(|e| {
        eprintln!("quant dataset error: {e}");
        std::process::exit(1);
    });

    let report = tournament::run_full_campaign(&univ, cpath, unlock_lockbox, threads);
    export::print_console_summary(&report);
    export::write_quant_bundle(Path::new(&viz_dir), &report).unwrap_or_else(|e| {
        eprintln!("quant export error: {e}");
        std::process::exit(1);
    });

    if let Some(port) = serve_port {
        serve_static_viz(Path::new(&viz_dir), port);
    }
}

fn serve_static_viz(viz_dir: &Path, port: u16) {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("cannot bind http://{addr}: {e}");
        std::process::exit(1);
    });
    println!("Quant Alpha Observatory live at http://{addr}/quant.html");
    for mut stream in listener.incoming().flatten() {
        let mut buf = [0u8; 2048];
        let n = stream.read(&mut buf).unwrap_or(0);
        if n == 0 {
            continue;
        }
        let req = String::from_utf8_lossy(&buf[..n]);
        let raw_path = req
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .unwrap_or("/quant.html");
        let clean = raw_path
            .split('?')
            .next()
            .unwrap_or("/quant.html")
            .trim_start_matches('/');
        let rel = if clean.is_empty() {
            "quant.html"
        } else {
            clean
        };
        if rel.contains("..") {
            continue;
        }
        let file_path = viz_dir.join(rel);
        if let Ok(body) = std::fs::read(&file_path) {
            let ctype = if rel.ends_with(".html") {
                "text/html; charset=utf-8"
            } else if rel.ends_with(".css") {
                "text/css; charset=utf-8"
            } else if rel.ends_with(".js") {
                "application/javascript; charset=utf-8"
            } else if rel.ends_with(".json") {
                "application/json; charset=utf-8"
            } else if rel.ends_with(".csv") {
                "text/csv; charset=utf-8"
            } else {
                "application/octet-stream"
            };
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(&body);
        } else {
            let msg = b"404 Not Found";
            let hdr = format!(
                "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                msg.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(msg);
        }
    }
}
