//! Same interface and timing boundaries as the archived experiment.
#[path = "../../eval/src/counters.rs"]
mod counters;
use std::io::{BufWriter, Write};

fn main() -> std::io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let data = std::fs::read(args.next().expect("INPUT.rows"))?;
    let threads = if cfg!(serial) { 1 } else { 6 };
    let start = counters::mark();
    let pairs = fastscan::exact::pairs(&data, threads).expect("invalid fingerprints");
    let cost = start.cost();
    eprintln!(
        "cpu {:.0} {:.0} {:.0}",
        cost.cycles, cost.instructions, cost.pcycles
    );
    println!(
        "released,{},{},{}",
        data.len() / 256,
        cost.secs,
        pairs.len()
    );
    if let Some(path) = args.next() {
        let mut out = BufWriter::new(std::fs::File::create_new(path)?);
        for (i, j) in pairs {
            out.write_all(&i.to_le_bytes())?;
            out.write_all(&j.to_le_bytes())?;
        }
        out.flush()?;
    }
    Ok(())
}
